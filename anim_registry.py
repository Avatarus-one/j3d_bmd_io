"""Per-object registry of J3D animations.

An animation is a named container for tracks.  A track is one action in a
specific format (BCK joint animation, BLK shape-key animation, ...) and for a
specific target (armature or mesh).  Actions are created lazily when keys are
created or imported, and empty tracks are removed automatically.
"""

from __future__ import annotations

import math
import os
import re

import bpy
from bpy.props import (
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList

from . import blender_common as bc
from . import blk_export
from .bck_common import LOOP_ITEMS
from .j3d import anim


LOOP_ENUM_ITEMS = [item for item in LOOP_ITEMS if item[0] != "AUTO"]

FORMAT_BCK = "BCK"
FORMAT_BLK = "BLK"
FORMAT_BTP = "BTP"
FORMAT_BPK = "BPK"
FORMAT_BRK = "BRK"
FORMAT_BTK = "BTK"
FORMAT_ICONS = {
    FORMAT_BCK: "ARMATURE_DATA",
    FORMAT_BLK: "SHAPEKEY_DATA",
    FORMAT_BTP: "RENDERLAYERS",
    FORMAT_BPK: "BRUSH_DATA",
    FORMAT_BRK: "COLOR",
    FORMAT_BTK: "ORIENTATION_VIEW",
}
FORMAT_META_KEYS = {
    FORMAT_BCK: "j3d_owner",
    FORMAT_BLK: "j3d_mesh",
    FORMAT_BTP: "j3d_material",
    FORMAT_BPK: "j3d_material",
    FORMAT_BRK: "j3d_material",
    FORMAT_BTK: "j3d_material",
}

# Cached (entry signature -> column widths) for the animation list.
_COLUMN_WIDTHS = {}

# Formats that animate material properties and therefore share one action per
# material and clip.  New material formats are added here.
MATERIAL_FORMATS = {FORMAT_BTP, FORMAT_BPK, FORMAT_BRK, FORMAT_BTK}
MATERIAL_FORMAT_ORDER = {
    FORMAT_BTP: 0,
    FORMAT_BPK: 1,
    FORMAT_BRK: 2,
    FORMAT_BTK: 3,
}

# Blender ID names are limited to 63 bytes. Uniqueness is inserted before the
# type suffix so it always stays last.
ACTION_NAME_MAX = 63

_SYNCING = False
_SYNC_SCHEDULED = False
_LAST_SYNC = None
_LAST_TARGET = None


# ---------------------------------------------------------------------------
# Object / registry lookup
# ---------------------------------------------------------------------------

def owner_for(obj):
    """Return the object that owns the animation list for *obj*."""
    if obj is None:
        return None

    if obj.type == "ARMATURE":
        return obj

    if obj.type == "MESH":
        arm = bc.target_armature(obj)

        if arm is not None and bc.is_bmd_object(arm):
            return arm

        return obj

    return None


def context_owner(context):
    """Animation owner targeted by the panels.

    Only BMD objects are considered.  Selecting an unrelated mesh or armature
    must not create animation data on it.
    """
    active = getattr(context, "active_object", None)
    owner = owner_for(active)

    if owner is not None and bc.is_bmd_object(owner):
        return owner

    # A non-BMD model is an explicit miss; do not fall back to another object.
    if active is not None and active.type in {"MESH", "ARMATURE"}:
        return None

    for obj in getattr(context, "selected_objects", ()) or ():
        owner = owner_for(obj)

        if owner is not None and bc.is_bmd_object(owner):
            return owner

    return None


def registry_for(obj):
    owner = owner_for(obj)

    if owner is None or not bc.is_bmd_object(owner):
        return None

    return owner.j3d_animations


def loop_mode_name(action):
    if action is None:
        return "ONCE"

    try:
        mode = int(action.get("bmd_loop_mode", anim.LOOP_ONCE))
    except (TypeError, ValueError):
        return "ONCE"

    if 0 <= mode < len(anim.LOOP_NAMES):
        return anim.LOOP_NAMES[mode]

    return "ONCE"


def find_animation(registry, name):
    if registry is None:
        return None

    key = str(name or "").strip().casefold()

    if not key:
        return None

    for entry in registry.animations:
        if entry.name.strip().casefold() == key:
            return entry

    return None


def _strip_numeric_suffix(name):
    """Remove Blender-style ``.001`` suffixes, including repeated ones."""
    text = str(name or "").strip()
    while True:
        stripped = bc.strip_blender_suffix(text)
        if stripped == text:
            return text
        text = stripped


def _entry_group_name(entry):
    """The imported clip name before Blender's ``.001`` uniqueness suffix."""
    if entry is None:
        return ""
    stored = entry.get("bmd_import_name")
    return str(stored) if stored else entry.name


def entry_display_name(entry):
    """Clip name shown in the UI and used as the exported file stem."""
    return _strip_numeric_suffix(_entry_group_name(entry)) or "animation"


def _entry_matches(entry, name, frame_start, frame_end, loop_mode):
    """True when *entry* has the same clip name, duration and loop mode."""
    if entry is None:
        return False
    return (_strip_numeric_suffix(_entry_group_name(entry)).casefold()
            == _strip_numeric_suffix(name).casefold()
            and int(entry.frame_start) == int(frame_start)
            and int(entry.frame_end) == int(frame_end)
            and str(entry.loop_mode) == str(loop_mode))


def _find_matching_entry(registry, name, frame_start, frame_end, loop_mode):
    """Find an entry that can receive another format of the same clip."""
    if registry is None:
        return None
    for entry in registry.animations:
        if _entry_matches(entry, name, frame_start, frame_end, loop_mode):
            return entry
    return None


def _has_group_entry(registry, name):
    """True when any entry already uses this imported clip name."""
    if registry is None:
        return False
    key = _strip_numeric_suffix(name).casefold()
    return any(_strip_numeric_suffix(_entry_group_name(entry)).casefold()
               == key for entry in registry.animations)


def unique_name(registry, base, exclude=None):
    base = str(base or "").strip() or "animation"
    exclude_ptr = exclude.as_pointer() if exclude is not None else None
    names = set()

    for entry in registry.animations:
        if exclude_ptr is not None and entry.as_pointer() == exclude_ptr:
            continue

        names.add(entry.name.strip().casefold())

    if base.casefold() not in names:
        return base

    index = 1

    while True:
        candidate = f"{base}.{index:03d}"

        if candidate.casefold() not in names:
            return candidate

        index += 1


def copy_name(registry, base):
    """Return the next Blender-style name for a copied animation."""
    base = str(base or "").strip() or "animation"
    match = re.match(r"^(.*)\.(\d{3})$", base)

    if match:
        stem = match.group(1)
        index = int(match.group(2)) + 1
    else:
        stem = base
        index = 1

    names = {entry.name.strip().casefold() for entry in registry.animations}

    while True:
        candidate = f"{stem}.{index:03d}"

        if candidate.casefold() not in names:
            return candidate

        index += 1


def sort_animations(registry):
    """Sort the animation list alphabetically, keeping the active entry."""
    global _SYNCING

    if registry is None or len(registry.animations) < 2:
        return

    active_name = None
    active_index = int(registry.active_index)
    names = [entry.name for entry in registry.animations]

    if 0 <= active_index < len(names):
        active_name = names[active_index]

    # Compute the final order once in Python, then reorder the collection with
    # as few moves as possible.  The old selection sort re-read every
    # CollectionProperty item for each comparison, which becomes very slow
    # while importing hundreds of animations.
    order = sorted(range(len(names)),
                   key=lambda i: (names[i].casefold(), names[i]))
    desired = [names[i] for i in order]
    current = names[:]
    previous = _SYNCING
    _SYNCING = True

    try:
        for i, name in enumerate(desired):
            if current[i] == name:
                continue

            j = current.index(name, i)
            registry.animations.move(j, i)
            current.insert(i, current.pop(j))

        if active_name is not None:
            for i, name in enumerate(current):
                if name == active_name:
                    registry.active_index = i
                    break
    finally:
        _SYNCING = previous


_SORT_PENDING = set()


def schedule_sort(registry):
    """Debounced sort after an inline rename edit."""
    if registry is None:
        return

    try:
        ptr = registry.as_pointer()
    except Exception:
        return

    if ptr in _SORT_PENDING:
        return

    _SORT_PENDING.add(ptr)

    def run():
        _SORT_PENDING.discard(ptr)

        try:
            sort_animations(registry)
            _tag_redraw()
        except Exception:
            pass

        return None

    bpy.app.timers.register(run, first_interval=0.15)


# ---------------------------------------------------------------------------
# Action helpers
# ---------------------------------------------------------------------------

def _action_slot(action):
    if action is not None and hasattr(action, "slots") and len(action.slots):
        return action.slots[0]

    return None


def _assign_action(owner, action_name):
    action = bpy.data.actions.get(action_name) if action_name else None

    if owner is None or action is None:
        return False

    animation_data = owner.animation_data or owner.animation_data_create()
    animation_data.action = action
    slot = _action_slot(action)

    if slot is not None and hasattr(animation_data, "action_slot"):
        try:
            animation_data.action_slot = slot
        except Exception:
            pass

    return True


def _clear_action(owner, action_name):
    action = bpy.data.actions.get(action_name) if action_name else None

    if owner is None or action is None:
        return

    animation_data = owner.animation_data

    if animation_data is not None and animation_data.action is action:
        animation_data.action = None


def _shape_keys(mesh):
    if mesh is None or mesh.type != "MESH" or mesh.data is None:
        return None

    return mesh.data.shape_keys


def _has_keys(action):
    if action is None:
        return False

    try:
        return any(len(fcurve.keyframe_points) > 0
                   for fcurve in action.fcurves)
    except Exception:
        return False


def ordered_tracks(tracks):
    """Tracks with material groups ordered by material and format.
    """
    others = []
    material = []
    for index, track in enumerate(tracks):
        if track.format in MATERIAL_FORMATS:
            material.append((index, track))
        else:
            others.append(track)
    material.sort(key=lambda item: (
        str(item[1].target).casefold(),
        MATERIAL_FORMAT_ORDER.get(item[1].format, 99),
        str(item[1].target),
        item[0]))
    return others + [track for _index, track in material]


def _owner_meshes(owner):
    if owner is None:
        return []

    if owner.type == "MESH":
        return [owner]

    if owner.type == "ARMATURE":
        return [obj for obj in bpy.data.objects
                if obj.type == "MESH" and bc.target_armature(obj) is owner]

    return []


# ---------------------------------------------------------------------------
# Track helpers
# ---------------------------------------------------------------------------

def _track_for(entry, fmt, target):
    for track in entry.tracks:
        if track.format == fmt and track.target == target:
            return track

    return None


def _set_track(entry, fmt, target, action_name):
    track = _track_for(entry, fmt, target)

    if track is None:
        track = entry.tracks.add()
        track.format = fmt
        track.target = target

    track.action_name = action_name
    return track


def _tag_action(action, fmt, target, entry_name):
    """Store the owning animation and target on an action."""
    if action is None:
        return

    try:
        if action.get("j3d_animation_name") != entry_name:
            action["j3d_animation_name"] = entry_name

        key = FORMAT_META_KEYS.get(fmt)

        if key and not action.get(key):
            action[key] = target
    except Exception:
        pass


def _new_entry(registry, name, frame_start=0, frame_end=0,
               loop_mode="ONCE"):
    """Add an animation entry without triggering UI callbacks."""
    global _SYNCING

    # Resolve the name before adding: a new item gets the default name
    # "Animation", which would otherwise make unique_name() append ".001".
    entry_name = unique_name(registry, name)
    _SYNCING = True

    try:
        entry = registry.animations.add()
        entry.name = entry_name
        entry["bmd_import_name"] = str(name or "").strip() or "animation"
        entry.frame_start = int(frame_start)
        entry.frame_end = int(frame_end)
        entry.loop_mode = loop_mode
    finally:
        _SYNCING = False

    return entry


def _track_action(track):
    return bpy.data.actions.get(track.action_name)


def _track_has_keys(track):
    action = _track_action(track)
    if not _has_keys(action):
        return False
    if track.format in MATERIAL_FORMATS:
        try:
            return any(
                bc.material_curve_format(curve.data_path) == track.format
                for curve in action.fcurves)
        except Exception:
            return False
    return True


def _has_btp_action(action):
    if action is None:
        return False
    try:
        return bool(bc.btp_curve_slots(action))
    except Exception:
        return False


def _has_bpk_action(action):
    if action is None:
        return False
    try:
        return any(curve.data_path == bc.BPK_COLOR_PATH
                   for curve in action.fcurves)
    except Exception:
        return False


def _has_brk_action(action):
    if action is None:
        return False
    try:
        return any(bc.material_curve_format(curve.data_path) == FORMAT_BRK
                   for curve in action.fcurves)
    except Exception:
        return False


def _has_btk_action(action):
    if action is None:
        return False
    try:
        return any(bc.material_curve_format(curve.data_path) == FORMAT_BTK
                   for curve in action.fcurves)
    except Exception:
        return False


def entry_has_format(entry, fmt):
    if entry is None:
        return False

    return any(track.format == fmt and _track_has_keys(track)
               for track in entry.tracks)


def entry_formats(entry):
    """Formats that actually contain keys in *entry*."""
    return {fmt for fmt in FORMAT_ICONS if entry_has_format(entry, fmt)}


def animation_name_conflict(registry, entry):
    """True when another same-named entry shares an animated format."""
    if registry is None or entry is None:
        return False
    name = entry_display_name(entry).casefold()
    formats = entry_formats(entry)
    if not formats:
        return False
    for other in registry.animations:
        if other.as_pointer() == entry.as_pointer():
            continue
        if entry_display_name(other).casefold() != name:
            continue
        if formats & entry_formats(other):
            return True
    return False


def _entry_action_names(entry):
    return [track.action_name for track in entry.tracks
            if track.action_name]


def _format_owner(fmt, target):
    """Return the datablock whose ``animation_data`` holds *fmt* actions."""
    if fmt == FORMAT_BCK:
        return bpy.data.objects.get(target)

    if fmt == FORMAT_BLK:
        return _shape_keys(bpy.data.objects.get(target))

    if fmt in MATERIAL_FORMATS:
        return bpy.data.materials.get(target)

    return None


def _format_owners(owner):
    """Yield ``(format, target, action_owner)`` for *owner*.

    New formats are added here; the rest of the registry is format-agnostic.
    """
    if owner is None:
        return

    if owner.type == "ARMATURE":
        yield FORMAT_BCK, owner.name, owner

    for mesh in _owner_meshes(owner):
        keys = _shape_keys(mesh)

        if keys is not None:
            yield FORMAT_BLK, mesh.name, keys

    seen_materials = set()
    for mesh in _owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None or material.name in seen_materials:
                continue
            animation_data = material.animation_data
            action = animation_data.action if animation_data is not None else None
            # BTP preview metadata is created only when a BTP track is set up;
            # it is not evidence of an animation on its own.  Only the action's
            # curves decide which material formats are active, or a BPK-only
            # action would be mistaken for BTP and its track pruned.
            btp = _has_btp_action(action)
            bpk = _has_bpk_action(action)
            brk = _has_brk_action(action)
            btk = _has_btk_action(action)
            if not (btp or bpk or brk or btk):
                continue
            seen_materials.add(material.name)
            if btp:
                yield FORMAT_BTP, material.name, material
            if bpk:
                yield FORMAT_BPK, material.name, material
            if brk:
                yield FORMAT_BRK, material.name, material
            if btk:
                yield FORMAT_BTK, material.name, material


def _format_targets(owner):
    """Yield ``(format, target, action_owner, active_action)`` for *owner*."""
    for fmt, target, action_owner in _format_owners(owner):
        animation_data = action_owner.animation_data
        action = animation_data.action if animation_data else None
        yield fmt, target, action_owner, action


def _assign_track(owner, track):
    action = _track_action(track)

    if action is None:
        return

    action_owner = _format_owner(track.format, track.target)

    if action_owner is not None:
        _assign_action(action_owner, action.name)


def _preview_has_hold(fmt, material):
    """True when the material is keeping a manually edited value."""
    if material is None:
        return False
    try:
        if fmt == FORMAT_BTP:
            from . import btp_preview
            return btp_preview.has_hold(material)
        if fmt == FORMAT_BPK:
            from . import bpk_preview
            return bpk_preview.has_hold(material)
        if fmt == FORMAT_BRK:
            from . import brk_preview
            return brk_preview.has_hold(material)
        if fmt == FORMAT_BTK:
            from . import btk_preview
            return btk_preview.has_hold(material)
    except Exception:
        pass
    return False


def _clear_track(owner, track, reset_preview=True, keep_action=False):
    action = _track_action(track)

    if action is None:
        return

    action_owner = _format_owner(track.format, track.target)

    if action_owner is not None and not keep_action:
        _clear_action(action_owner, action.name)

    if action_owner is None or not reset_preview:
        return

    if track.format == FORMAT_BTP:
        # The material keeps its last texture index when the action goes away;
        # fall back to the material's default (the keys are gone).
        try:
            from . import btp_preview
            btp_preview.reset_material(action_owner)
        except Exception:
            pass
    elif track.format == FORMAT_BPK:
        try:
            from . import bpk_preview
            bpk_preview.reset_material(action_owner)
        except Exception:
            pass
    elif track.format == FORMAT_BRK:
        try:
            from . import brk_preview
            brk_preview.reset_material(action_owner)
        except Exception:
            pass
    elif track.format == FORMAT_BTK:
        try:
            from . import btk_preview
            btk_preview.reset_material(action_owner)
        except Exception:
            pass


def _action_used_elsewhere(registry, action_name, exclude=None):
    if registry is None:
        return False

    exclude_name = exclude.name if exclude is not None else None

    for entry in registry.animations:
        if exclude_name is not None and entry.name == exclude_name:
            continue

        if any(track.action_name == action_name for track in entry.tracks):
            return True

    return False


def _animation_data_owners():
    """Yield every datablock that can own animation data for our formats."""
    for obj in bpy.data.objects:
        yield obj
        data = obj.data
        if data is not None:
            yield data
    for material in bpy.data.materials:
        yield material
        tree = getattr(material, "node_tree", None)
        if tree is not None:
            yield tree
    yield from bpy.data.shape_keys
    yield from bpy.data.node_groups
    yield from bpy.data.scenes
    yield from bpy.data.worlds


def _action_is_assigned(action):
    """True while any datablock still uses *action* as its active action.

    Removing such an action frees it underneath the depsgraph and the owner's
    animation data, which crashes later in Blender's action-slot lookup.
    """
    if action is None:
        return False

    for owner in _animation_data_owners():
        animation_data = getattr(owner, "animation_data", None)
        if animation_data is not None and animation_data.action is action:
            return True

    return False


def _unique_action_name(base, fmt, action, target=None):
    """Return an action name for one track.

    Material formats share one action and normally use ``<base>.mat``.  BPK
    actions are named ``<animation>.<material>`` instead: one BPK file usually
    contains several material tracks, and material names are easier to tell
    apart than Blender's ``.001`` suffix.
    """
    if fmt in MATERIAL_FORMATS and target:
        material = bpy.data.materials.get(target)
        material_name = (bc.material_export_name(material)
                         if material is not None
                         else bc.strip_blender_suffix(target))
        suffix = f".{material_name or 'material'}"
        if len(suffix) >= ACTION_NAME_MAX:
            suffix = suffix[:ACTION_NAME_MAX - 1]
    elif fmt in MATERIAL_FORMATS:
        suffix = ".mat"
    else:
        suffix = f".{fmt.lower()}"
    index = 0

    while True:
        index_part = "" if index == 0 else f".{index:03d}"
        limit = ACTION_NAME_MAX - len(suffix) - len(index_part)

        if limit < 1:
            limit = 1

        candidate = base[:limit] + index_part + suffix
        existing = bpy.data.actions.get(candidate)

        if existing is None or existing.as_pointer() == action.as_pointer():
            return candidate

        index += 1


def _action_shared_by_other_owner(registry, action, fmt, target):
    """True when *action* also belongs to another format or material."""
    if registry is None or action is None:
        return False

    name = action.name

    for entry in registry.animations:
        for track in entry.tracks:
            if track.action_name != name:
                continue
            if track.format != fmt or track.target != target:
                return True

    return False


def _set_action_name(action, entry, registry, fmt, target):
    """Name a track action ``<animation>.<type>`` unless shared.

    Material actions are named by the importer/rename path as
    ``<animation>.<material>``.  Generic scans and registrations must keep an
    existing name: old scenes are not migrated automatically.
    """
    if action is None:
        return None

    if fmt in MATERIAL_FORMATS:
        return action.name

    # Every material format of a clip shares one action.  Renaming it when a
    # second format is added would invalidate the action_name stored by the
    # first format's track, so a shared action keeps its current name.
    if _action_shared_by_other_owner(registry, action, fmt, target):
        return action.name

    if registry is not None and _action_used_elsewhere(registry, action.name,
                                                       exclude=entry):
        return action.name

    desired = _unique_action_name(entry.name, fmt, action)

    if action.name != desired:
        action.name = desired

    return action.name


def name_material_entry_actions(entry, registry):
    """Give freshly imported material actions ``<animation>.<material>`` names.

    This covers BTP, BPK and future material formats.  Existing scenes are
    intentionally not migrated: this is called by the importers and by an
    explicit clip rename only.
    """
    if entry is None or registry is None:
        return

    for track in entry.tracks:
        if track.format not in MATERIAL_FORMATS:
            continue
        action = _track_action(track)
        if action is None:
            continue
        if _action_used_elsewhere(registry, action.name, exclude=entry):
            continue
        desired = _unique_action_name(entry.name, track.format, action,
                                      track.target)
        if action.name == desired:
            continue
        old_name = action.name
        action.name = desired
        for item in registry.animations:
            for other in item.tracks:
                if other.action_name == old_name:
                    other.action_name = desired


def _prune_tracks(entry, registry, owner=None, remove_actions=True):
    """Remove tracks whose actions are missing or have no keys."""
    changed = False

    for index in reversed(range(len(entry.tracks))):
        track = entry.tracks[index]
        action = _track_action(track)

        if action is not None and _track_has_keys(track):
            continue

        if owner is not None:
            # Deleting the last key prunes the registry track; keep the
            # manually edited value that is still being held on this frame.
            material = _format_owner(track.format, track.target)
            keep_preview = (action is not None
                            and _preview_has_hold(track.format, material))
            # BPK/BRK/BTP tracks of one material share a single action.
            # Detaching it because one format lost its keys would also stop
            # the formats that still have keys.
            keep_action = (action is not None and any(
                other_index != index
                and other.target == track.target
                and other.action_name == action.name
                and _track_has_keys(other)
                for other_index, other in enumerate(entry.tracks)))
            _clear_track(owner, track, reset_preview=not keep_preview,
                         keep_action=keep_action)

        entry.tracks.remove(index)
        changed = True

        if (remove_actions and action is not None
                and not _action_used_elsewhere(registry, action.name)):
            if action.users <= 1 and not _action_is_assigned(action):
                try:
                    bpy.data.actions.remove(action)
                except Exception:
                    pass

    return changed


# ---------------------------------------------------------------------------
# Migration from the old fixed armature_action / shape_actions schema
# ---------------------------------------------------------------------------

def _migrate_entry(entry, owner):
    if entry.armature_action:
        _set_track(entry, FORMAT_BCK, owner.name, entry.armature_action)
        entry.armature_action = ""

    for shape in list(entry.shape_actions):
        _set_track(entry, FORMAT_BLK, shape.mesh_name, shape.action_name)

    if len(entry.shape_actions):
        entry.shape_actions.clear()


def migrate_registry(owner):
    registry = registry_for(owner)

    if registry is None:
        return

    for entry in registry.animations:
        _migrate_entry(entry, owner)


# ---------------------------------------------------------------------------
# Activation / range / loop mode
# ---------------------------------------------------------------------------

def _apply_loop_mode(entry):
    try:
        mode = anim.LOOP_NAMES.index(entry.loop_mode)
    except ValueError:
        mode = anim.LOOP_ONCE

    for track in entry.tracks:
        action = _track_action(track)

        if action is not None:
            try:
                action["bmd_loop_mode"] = int(mode)
            except Exception:
                pass


def _apply_range(context, entry, set_frame=True):
    scene = getattr(context, "scene", None)

    if scene is None:
        return

    start = int(entry.frame_start)
    end = max(start, int(entry.frame_end))
    scene.frame_start = start
    scene.frame_end = end

    if set_frame:
        try:
            scene.frame_set(start)
        except Exception:
            pass


def _active_entry(registry):
    if registry is None or not registry.animations:
        return None

    index = min(max(int(registry.active_index), 0),
                len(registry.animations) - 1)
    return registry.animations[index]


def _select_entry(registry, entry):
    name = entry.name

    for index, item in enumerate(registry.animations):
        if item.name == name:
            registry.active_index = index
            return


def reset_to_rest(context, owner):
    """Reset the owner's pose bones and shape keys to their rest values."""
    if owner is None:
        return

    if owner.type == "ARMATURE":
        animation_data = owner.animation_data

        if animation_data is not None:
            animation_data.action = None

        for pose_bone in owner.pose.bones:
            pose_bone.matrix_basis.identity()

    for mesh in _owner_meshes(owner):
        keys = _shape_keys(mesh)

        if keys is None:
            continue

        animation_data = keys.animation_data

        if animation_data is not None:
            animation_data.action = None

        for block in keys.key_blocks[1:]:
            block.value = 0.0

    # Reset every material animation field that still has a track, even when
    # neither the current nor the next clip animates that format.  Relying on
    # the current action alone leaves manually edited values alive when the
    # switch goes from one unkeyed clip to another.
    targets = {}
    for fmt, _target, action_owner in _format_owners(owner):
        if fmt in MATERIAL_FORMATS:
            targets[(fmt, action_owner.as_pointer())] = action_owner
    for mesh in _owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None:
                continue
            try:
                tracks = material.bmd.tracks
            except Exception:
                continue
            for track in tracks:
                if track.type in MATERIAL_FORMATS:
                    targets[(track.type, material.as_pointer())] = material

    for (fmt, _pointer), action_owner in targets.items():
        animation_data = action_owner.animation_data
        if animation_data is not None:
            animation_data.action = None
        try:
            if fmt == FORMAT_BTP:
                from . import btp_preview
                btp_preview.reset_material(action_owner)
            elif fmt == FORMAT_BRK:
                from . import brk_preview
                brk_preview.reset_material(action_owner)
            elif fmt == FORMAT_BTK:
                from . import btk_preview
                btk_preview.reset_material(action_owner)
            else:
                from . import bpk_preview
                bpk_preview.reset_material(action_owner)
        except Exception:
            pass


def activate_animation(context, owner, entry):
    global _LAST_SYNC

    if owner is None or entry is None:
        return

    _LAST_SYNC = None
    migrate_registry(owner)
    repair_registry_targets(owner)
    registry = registry_for(owner)

    reset_to_rest(context, owner)

    if registry is not None:
        _prune_tracks(entry, registry, owner)

    # Attach every action before preparing the preview: a preview built from
    # the previous (or missing) action would miss constant colours until the
    # next animated frame, which never comes for a single-key entry.
    for track in entry.tracks:
        _assign_track(owner, track)

    for track in entry.tracks:
        if track.format == FORMAT_BTP:
            try:
                from . import btp_preview
                material = bpy.data.materials.get(track.target)
                action = _track_action(track)
                slots = bc.btp_curve_slots(action) if action else {0}
                if material is not None:
                    for tex_no in slots:
                        btp_preview.prepare_preview(
                            material, owner, None, tex_no)
            except Exception:
                pass
        elif track.format == FORMAT_BPK:
            try:
                from . import bpk_preview
                material = bpy.data.materials.get(track.target)
                if material is not None:
                    bpk_preview.prepare_material(material)
            except Exception:
                pass
        elif track.format == FORMAT_BRK:
            try:
                from . import brk_preview
                material = bpy.data.materials.get(track.target)
                if material is not None:
                    brk_preview.prepare_material(material)
            except Exception:
                pass
        elif track.format == FORMAT_BTK:
            try:
                from . import btk_preview
                material = bpy.data.materials.get(track.target)
                if material is not None:
                    btk_preview.prepare_material(material)
            except Exception:
                pass

    # The material track list mirrors every format animated by its actions.
    try:
        from . import btp_preview, bpk_preview, brk_preview, btk_preview
        for mesh in _owner_meshes(owner):
            for slot in mesh.material_slots:
                if slot.material is not None:
                    btp_preview.sync_material_track_fields(slot.material)
                    bpk_preview.sync_material_track_fields(slot.material)
                    brk_preview.sync_material_track_fields(slot.material)
                    btk_preview.sync_material_track_fields(slot.material)
    except Exception:
        pass

    _apply_range(context, entry)
    _apply_loop_mode(entry)
    view_layer = getattr(context, "view_layer", None)

    if view_layer is not None:
        try:
            view_layer.update()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Register imported actions
# ---------------------------------------------------------------------------

def register_armature_action(owner, action, name, frame_start=0,
                             frame_end=0, loop_mode="ONCE", select=True,
                             sort=True):
    """Add or update a BCK track in the owner's animation list."""
    migrate_registry(owner)
    registry = registry_for(owner)

    if registry is None or action is None:
        return None

    entry = _find_matching_entry(registry, name, frame_start, frame_end,
                                 loop_mode)
    created = entry is None

    if created:
        entry = _new_entry(registry, name, frame_start, frame_end, loop_mode)

    action_name = _set_action_name(action, entry, registry, FORMAT_BCK,
                                   owner.name)
    _set_track(entry, FORMAT_BCK, owner.name, action_name)
    action.use_fake_user = True
    _tag_action(action, FORMAT_BCK, owner.name, entry.name)

    if created:
        _apply_loop_mode(entry)

    entry_name = entry.name

    if select:
        _select_entry(registry, entry)

    if sort:
        sort_animations(registry)
        return find_animation(registry, entry_name) or entry

    return entry


def register_shape_action(mesh, action, name, frame_start=0,
                          frame_end=0, loop_mode="ONCE", select=True,
                          sort=True):
    """Add or update a BLK track for *mesh* in the owner's animation list."""
    owner = owner_for(mesh)
    migrate_registry(owner)
    registry = registry_for(owner)

    if registry is None or action is None or mesh is None:
        return None

    entry = _find_matching_entry(registry, name, frame_start, frame_end,
                                 loop_mode)
    created = entry is None

    if created:
        entry = _new_entry(registry, name, frame_start, frame_end, loop_mode)

    action_name = _set_action_name(action, entry, registry, FORMAT_BLK,
                                   mesh.name)
    _set_track(entry, FORMAT_BLK, mesh.name, action_name)
    action.use_fake_user = True
    _tag_action(action, FORMAT_BLK, mesh.name, entry.name)

    if created:
        _apply_loop_mode(entry)

    entry_name = entry.name

    if select:
        _select_entry(registry, entry)

    if sort:
        sort_animations(registry)
        return find_animation(registry, entry_name) or entry

    return entry


def material_action_for(owner, material, name, frame_start=0, frame_end=0,
                        loop_mode="ONCE"):
    """Action that holds every material animation format of a clip.

    A material can only have one active action, so all material formats of one
    clip share it.  Clips with the same name but a different duration or loop
    mode are separate animations and must not share an action either.
    """
    if material is None:
        return None

    registry = registry_for(owner)
    matching = (_find_matching_entry(registry, name, frame_start, frame_end,
                                     loop_mode)
                if registry is not None else None)
    tag_name = None

    if matching is not None:
        for track in matching.tracks:
            if track.target != material.name:
                continue
            action = _track_action(track)
            if action is not None:
                return action
        tag_name = matching.name
    elif registry is None or not _has_group_entry(registry, name):
        # The track was pruned: reuse the action tagged with the same clip
        # only when no entry with this name exists (otherwise it belongs to a
        # different duration/loop variant).
        tag_name = name

    if tag_name:
        for action in bpy.data.actions:
            try:
                if (action.get("j3d_material") == material.name
                        and str(action.get("j3d_animation_name") or "")
                        == tag_name):
                    return action
            except Exception:
                pass

        animation_data = material.animation_data
        action = (animation_data.action
                  if animation_data is not None else None)
        if action is not None:
            stored = str(action.get("j3d_animation_name") or "")
            if stored == tag_name:
                return action

    return None


def register_material_action(owner, material, action, name, fmt=FORMAT_BTP,
                             frame_start=0, frame_end=0, loop_mode="ONCE",
                             select=True, sort=True):
    """Add or update one material animation track in *owner*'s list."""
    migrate_registry(owner)
    registry = registry_for(owner)

    if (registry is None or action is None or material is None
            or owner is None):
        return None

    entry = _find_matching_entry(registry, name, frame_start, frame_end,
                                 loop_mode)
    created = entry is None

    if created:
        entry = _new_entry(registry, name, frame_start, frame_end, loop_mode)

    action_name = _set_action_name(action, entry, registry, fmt,
                                   material.name)
    _set_track(entry, fmt, material.name, action_name)
    action.use_fake_user = True
    _tag_action(action, fmt, material.name, entry.name)

    if fmt == FORMAT_BTP:
        try:
            from . import btp_preview
            btp_preview.set_step_interpolation(action)
        except Exception:
            pass
    elif fmt == FORMAT_BPK:
        try:
            from . import bpk_preview
            bpk_preview.prepare_material(material)
        except Exception:
            pass
    elif fmt == FORMAT_BRK:
        try:
            from . import brk_preview
            brk_preview.prepare_material(material)
        except Exception:
            pass
    elif fmt == FORMAT_BTK:
        try:
            from . import btk_preview
            btk_preview.prepare_material(material)
        except Exception:
            pass

    if created:
        _apply_loop_mode(entry)

    entry_name = entry.name

    if select:
        _select_entry(registry, entry)

    if sort:
        sort_animations(registry)
        return find_animation(registry, entry_name) or entry

    return entry


def register_btp_action(owner, material, action, name, frame_start=0,
                        frame_end=0, loop_mode="ONCE", select=True,
                        sort=True):
    """Add or update a BTP track for *material* in *owner*'s list."""
    return register_material_action(
        owner, material, action, name, FORMAT_BTP,
        frame_start=frame_start, frame_end=frame_end, loop_mode=loop_mode,
        select=select, sort=sort)


# ---------------------------------------------------------------------------
# Create / copy / delete
# ---------------------------------------------------------------------------

def create_animation(context, owner, base_name="animation"):
    """Create an empty animation container (no actions yet)."""
    migrate_registry(owner)
    registry = registry_for(owner)

    if registry is None:
        return None

    scene = context.scene
    entry = _new_entry(registry, base_name, scene.frame_start,
                       scene.frame_end, "ONCE")
    entry_name = entry.name
    _select_entry(registry, entry)
    sort_animations(registry)
    entry = find_animation(registry, entry_name) or entry
    activate_animation(context, owner, entry)
    return entry


def remove_animation_track(context, owner, entry, fmt, target):
    """Remove one track (format + target) from an animation entry."""
    registry = registry_for(owner)
    if registry is None or entry is None:
        return False
    track = _track_for(entry, fmt, target)
    if track is None or not _track_has_keys(track):
        return False
    action = _track_action(track)
    action_name = track.action_name
    active = _active_entry(registry)
    was_active = active is not None and active.name == entry.name
    shared_elsewhere = (
        action is not None
        and _action_used_elsewhere(registry, action_name, exclude=entry))

    if fmt in MATERIAL_FORMATS and action is not None:
        if shared_elsewhere:
            # The action is used by another clip; editing its curves would
            # silently change that clip too.
            return False
        bc.clear_material_curves(action, fmt)
        still_used = any(
            other.action_name == action_name and other.as_pointer() != track.as_pointer()
            for other in entry.tracks)
        if not still_used:
            _clear_track(owner, track, reset_preview=True)
    else:
        _clear_track(owner, track)

    index = next(
        (i for i, item in enumerate(entry.tracks)
         if item.as_pointer() == track.as_pointer()), -1)
    if index < 0:
        return False
    entry.tracks.remove(index)

    if not shared_elsewhere:
        _delete_unused_action(registry, action)

    if was_active:
        activate_animation(context, owner, entry)
    return True


def _delete_unused_action(registry, action):
    """Remove a free action datablock that no registry track references."""
    if action is None:
        return
    if _action_used_elsewhere(registry, action.name):
        return
    if action.users > 1 or _action_is_assigned(action):
        return
    try:
        bpy.data.actions.remove(action)
    except Exception:
        pass


def _copy_material_curves(source, target, formats, internals=None,
                          source_material=None, target_material=None):
    """Copy curves of the selected material *formats* into another action.

    *internals* optionally limits copying to the named internal tracks; it is
    either a set of keys or a ``{format: set(keys)}`` mapping.  BRK/BPK values
    are converted with the same helper used by BMD Material and Retarget
    Animations.
    """
    if source is None or target is None:
        return
    converter = None
    if source_material is not None and target_material is not None:
        from . import brk_preview

        converter = brk_preview.material_curve_converter
    for curve in source.fcurves:
        fmt = bc.material_curve_format(curve.data_path)
        if fmt not in formats:
            continue
        internal_key = _material_internal_key(fmt, curve.data_path)
        if internals is not None:
            allowed = (internals.get(fmt) if isinstance(internals, dict)
                       else internals)
            if allowed is not None and internal_key not in allowed:
                continue
        if target.fcurves.find(curve.data_path,
                               index=curve.array_index) is not None:
            continue
        value_map = None
        if converter is not None:
            value_map = converter(fmt, source_material, target_material,
                                  internal_key, internal_key,
                                  curve.array_index)
        group = curve.group.name if curve.group is not None else ""
        new = target.fcurves.new(curve.data_path, index=curve.array_index,
                                 action_group=group)
        new.extrapolation = curve.extrapolation
        for key in curve.keyframe_points:
            value = key.co.y if value_map is None else value_map(key.co.y)
            point = new.keyframe_points.insert(
                key.co.x, value, options={"FAST"})
            point.interpolation = key.interpolation
            point.easing = key.easing
            point.handle_left_type = key.handle_left_type
            point.handle_right_type = key.handle_right_type
            if value_map is None:
                point.handle_left = key.handle_left
                point.handle_right = key.handle_right
            else:
                point.handle_left = (
                    key.handle_left[0], value_map(key.handle_left[1]))
                point.handle_right = (
                    key.handle_right[0], value_map(key.handle_right[1]))
        new.update()


def _convert_material_curves(action, formats, source_material,
                             target_material):
    """Convert material curves already copied into *action*."""
    if action is None or source_material is None or target_material is None:
        return
    from . import brk_preview

    for curve in action.fcurves:
        fmt = bc.material_curve_format(curve.data_path)
        if fmt not in formats:
            continue
        internal_key = _material_internal_key(fmt, curve.data_path)
        if internal_key not in formats[fmt]:
            continue
        value_map = brk_preview.material_curve_converter(
            fmt, source_material, target_material,
            internal_key, internal_key, curve.array_index)
        if value_map is None:
            continue
        for key in curve.keyframe_points:
            key.co[1] = value_map(key.co[1])
            key.handle_left[1] = value_map(key.handle_left[1])
            key.handle_right[1] = value_map(key.handle_right[1])
        curve.update()


def _material_internal_key(fmt, path):
    """Stable key of one internal material track (BRK register, BTK matrix)."""
    if fmt == "BPK":
        return "color" if path == bc.BPK_COLOR_PATH else None
    if fmt == "BRK":
        item = bc.brk_curve_item(path)
        return f"{item[0]}{item[1]}" if item is not None else None
    if fmt == "BTP":
        slot = bc.btp_curve_slot_from_path(path)
        return f"s{slot}" if slot is not None else None
    if fmt == "BTK":
        index = bc.btk_curve_index(path)
        return f"m{index}" if index is not None else None
    return None


def _material_internal_label(fmt, key):
    try:
        number = int(key[1:])
    except (TypeError, ValueError):
        number = 0
    if fmt == "BPK":
        return "Material Color"
    if fmt == "BRK":
        return f"TEV Color {bc.brk_track_label(bc.brk_track_number(key[0], number))}"
    if fmt == "BTP":
        return f"Texture Index [{number}]"
    if fmt == "BTK":
        return f"Tex Mtx {number}"
    return key


def _material_internal_sort(key):
    if key == "color":
        return (0, 0)
    try:
        number = int(key[1:])
    except (TypeError, ValueError):
        number = 0
    if key[:1] in ("c", "k"):
        return (1 if key[0] == "c" else 2, number)
    return (3, number)


def _track_internal_items(action, fmt):
    """``(key, label)`` pairs of the internal tracks present in *action*."""
    found = {}
    if action is None:
        return []
    try:
        curves = list(action.fcurves)
    except Exception:
        return []
    for curve in curves:
        if bc.material_curve_format(curve.data_path) != fmt:
            continue
        key = _material_internal_key(fmt, curve.data_path)
        if key is not None:
            found[key] = _material_internal_label(fmt, key)
    return [(key, found[key])
            for key in sorted(found, key=_material_internal_sort)]


def _track_internal_keys(action, fmt):
    return {key for key, _label in _track_internal_items(action, fmt)}


def _keep_material_internals(action, fmt, keep):
    """Remove the *fmt* curves whose internal track is not in *keep*."""
    if action is None:
        return
    if keep is None:
        return
    for curve in list(action.fcurves):
        if bc.material_curve_format(curve.data_path) != fmt:
            continue
        key = _material_internal_key(fmt, curve.data_path)
        if key not in keep:
            action.fcurves.remove(curve)


def _animation_copy_destination_material(owner, state, name):
    """Material that should receive copied tracks.

    A material that is still shared with another model is copied for this owner
    before its first animation track is added; the other model keeps the
    original material and its own animation.
    """
    material = bpy.data.materials.get(str(name))
    if material is None or owner is None:
        return str(name)
    registry = registry_for(owner)
    if registry is not None:
        for entry in registry.animations:
            for track in entry.tracks:
                if (track.format in MATERIAL_FORMATS
                        and track.target == material.name
                        and _track_has_keys(track)):
                    return material.name
    from . import blender_mat
    if blender_mat._other_material_owner(material, owner) is None:
        return material.name
    blender_mat.ensure_owner_material_copies(owner, materials={material})
    for candidate in bc.owner_materials(owner):
        if candidate is material:
            return material.name
        if str(candidate.get(bc.MATERIAL_COPY_OF_PROP) or "") == material.name:
            return candidate.name
    return material.name


def copy_animation_tracks(context, owner, source_entry, target_entry,
                          format_targets, new_name=None):
    """Copy selected tracks into a new/existing clip.

    Each entry of *format_targets* is ``(format, target)`` for a whole track,
    ``(format, target, internal)`` for one internal material track (a BRK
    register, a BTK matrix or a BTP slot), or
    ``(format, source_target, internal, dest_target)`` when a material group is
    retargeted to another material.
    """
    registry = registry_for(owner)
    if registry is None or source_entry is None or not format_targets:
        return None

    created = target_entry is None
    if created:
        base = str(new_name or "").strip() or copy_name(registry,
                                                        source_entry.name)
        target_entry = _new_entry(registry, base, source_entry.frame_start,
                                  source_entry.frame_end,
                                  source_entry.loop_mode)
        target_name = target_entry.name
        target_entry = find_animation(registry, target_name) or target_entry
        _apply_loop_mode(target_entry)
    target_name = target_entry.name

    existing_simple = {(track.format, track.target)
                       for track in target_entry.tracks
                       if (_track_has_keys(track)
                           and track.format not in MATERIAL_FORMATS)}
    existing_internals = {}
    for track in target_entry.tracks:
        if not _track_has_keys(track):
            continue
        if track.format not in MATERIAL_FORMATS:
            continue
        keys = _track_internal_keys(_track_action(track), track.format)
        if keys:
            existing_internals.setdefault(
                (track.format, track.target), set()).update(keys)

    wanted_simple = []
    wanted_internal = {}
    for entry in format_targets:
        if len(entry) == 2:
            fmt, source_target = entry
            internal = None
            dest_target = source_target
        elif len(entry) == 3:
            fmt, source_target, internal = entry
            dest_target = source_target
        else:
            fmt, source_target, internal, dest_target = entry
        fmt = str(fmt)
        source_target = str(source_target)
        dest_target = str(dest_target)
        if fmt in MATERIAL_FORMATS:
            if internal is None:
                track = _track_for(source_entry, fmt, source_target)
                keys = (_track_internal_keys(_track_action(track), fmt)
                        if track is not None else set())
            else:
                keys = {str(internal)}
            keys -= existing_internals.get((fmt, dest_target), set())
            if keys:
                data = wanted_internal.setdefault(
                    (fmt, dest_target),
                    {"source": source_target, "keys": set()})
                data["keys"].update(keys)
        elif (fmt, dest_target) not in existing_simple:
            wanted_simple.append((fmt, source_target, dest_target))

    if not wanted_simple and not wanted_internal:
        return target_entry if not created else None

    material_groups = {}
    for fmt, source_target, dest_target in wanted_simple:
        track = _track_for(source_entry, fmt, source_target)
        if track is None or not _track_has_keys(track):
            continue
        old = _track_action(track)
        if old is None:
            continue
        new = old.copy()
        new.use_fake_user = True
        new.name = _unique_action_name(target_entry.name, fmt, new,
                                       dest_target)
        _tag_action(new, fmt, dest_target, target_entry.name)
        _set_track(target_entry, fmt, dest_target, new.name)

    for (fmt, dest_target), data in wanted_internal.items():
        track = _track_for(source_entry, fmt, data["source"])
        if track is None or not _track_has_keys(track):
            continue
        group = material_groups.setdefault(
            (dest_target, track.action_name),
            {"source_material": track.target, "formats": {}})
        group["formats"].setdefault(fmt, set()).update(data["keys"])

    for (target, action_name), group in material_groups.items():
        source_action = bpy.data.actions.get(action_name)
        if source_action is None:
            continue
        formats = group["formats"]
        source_material = bpy.data.materials.get(group["source_material"])
        target_material = bpy.data.materials.get(target)
        target_action = None
        for track in target_entry.tracks:
            if (track.target == target and track.format in MATERIAL_FORMATS):
                candidate = _track_action(track)
                if candidate is not None:
                    target_action = candidate
                    break
        if target_action is None:
            target_action = source_action.copy()
            target_action.use_fake_user = True
            for other in MATERIAL_FORMATS:
                if other in formats:
                    _keep_material_internals(target_action, other,
                                             formats[other])
                else:
                    bc.clear_material_curves(target_action, other)
            _convert_material_curves(target_action, formats,
                                     source_material, target_material)
            target_action.name = _unique_action_name(
                target_entry.name, next(iter(formats)), target_action, target)
        else:
            _copy_material_curves(source_action, target_action, set(formats),
                                  formats, source_material, target_material)
            target_action.use_fake_user = True
        for fmt in sorted(formats):
            _set_track(target_entry, fmt, target, target_action.name)
            _tag_action(target_action, fmt, target, target_entry.name)

    _select_entry(registry, target_entry)
    if created:
        sort_animations(registry)
        result = find_animation(registry, target_name) or target_entry
        activate_animation(context, owner, result)
        return result
    activate_animation(context, owner, target_entry)
    return target_entry


def delete_animation(context, owner, entry):
    migrate_registry(owner)
    registry = registry_for(owner)

    if registry is None or entry is None:
        return False

    action_names = _entry_action_names(entry)

    for track in entry.tracks:
        _clear_track(owner, track)

    index = next(
        (i for i, item in enumerate(registry.animations)
         if item.name == entry.name), -1)

    if index < 0:
        return False

    registry.animations.remove(index)

    for action_name in action_names:
        if _action_used_elsewhere(registry, action_name):
            continue

        action = bpy.data.actions.get(action_name)

        if action is None or action.users > 1 or _action_is_assigned(action):
            continue

        try:
            bpy.data.actions.remove(action)
        except Exception:
            pass

    if registry.animations:
        registry.active_index = min(index, len(registry.animations) - 1)
        activate_animation(context, owner, _active_entry(registry))
    else:
        registry.active_index = 0
        reset_to_rest(context, owner)

    return True


# ---------------------------------------------------------------------------
# Property callbacks
# ---------------------------------------------------------------------------

def _active_changed(self, context):
    if _SYNCING:
        return

    # ``active_index`` belongs to this registry, so apply the entry to the
    # registry's own owner.  Using ``context.active_object`` here activated the
    # new clip on an unrelated object and reset that object's animation.
    owner = owner_for(self.id_data)

    if owner is None:
        owner = owner_for(context.active_object)

    activate_animation(context, owner, _active_entry(self))


def _range_changed(self, context):
    if _SYNCING:
        return

    owner = owner_for(self.id_data)

    if owner is None:
        return

    registry = registry_for(owner)
    entry = _active_entry(registry)

    if entry is not None and entry.as_pointer() == self.as_pointer():
        _apply_range(context, self, set_frame=False)


def _loop_changed(self, context):
    if _SYNCING:
        return

    _apply_loop_mode(self)


def _rename_entry_actions(entry, registry, name):
    """Rename all actions of *entry* after an explicit clip rename.

    The actions are grouped by pointer first: when several tracks share one
    material action, renaming it through the first track would leave the other
    tracks pointing at a stale action name.
    """
    groups = {}

    for track in entry.tracks:
        action = _track_action(track)

        if action is None:
            continue

        key = action.as_pointer()

        if key not in groups:
            groups[key] = (action, [])

        groups[key][1].append(track)

    for action, tracks in groups.values():
        if _action_used_elsewhere(registry, action.name, exclude=entry):
            new_name = action.name
        else:
            material_track = next(
                (track for track in tracks
                 if track.format in MATERIAL_FORMATS), None)
            fmt = (material_track.format if material_track is not None
                   else tracks[0].format)
            target = (material_track.target
                      if material_track is not None else None)
            desired = _unique_action_name(name, fmt, action, target)

            if action.name != desired:
                action.name = desired

            new_name = action.name

        for track in tracks:
            track.action_name = new_name
            _tag_action(action, track.format, track.target, name)


def _name_changed(self, context):
    global _SYNCING

    if _SYNCING:
        return

    name = self.name.strip()
    owner = self.id_data
    registry = registry_for(owner) if owner is not None else None
    _SYNCING = True

    try:
        if not name:
            name = "animation"

        if registry is not None:
            unique = unique_name(registry, name, exclude=self)

            if self.name != unique:
                self.name = unique
            self["bmd_import_name"] = self.name

            name = unique

        _rename_entry_actions(self, registry, name)
    finally:
        _SYNCING = False

    schedule_sort(registry)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class J3DShapeActionItem(PropertyGroup):
    """Legacy BLK target list, migrated into ``tracks`` on load."""

    mesh_name: StringProperty()
    action_name: StringProperty()


class J3DAnimationTrack(PropertyGroup):
    format: StringProperty()
    target: StringProperty()
    action_name: StringProperty()


def _animation_tooltip_get(self):
    """Useful list-row tooltip: formats, range and loop mode."""
    try:
        formats = ", ".join(
            fmt for fmt in FORMAT_ICONS if entry_has_format(self, fmt))
        if not formats:
            formats = "No animation data"
        return (f"{entry_display_name(self)}\n"
                f"Formats: {formats}\n"
                f"Range: {int(self.frame_start)}..{int(self.frame_end)} "
                f"({self.loop_mode})")
    except Exception:
        return entry_display_name(self)


def _animation_display_name_get(self):
    return entry_display_name(self)


def _animation_display_name_set(self, value):
    # Editing the visible name updates the real (unique) entry name.
    self.name = str(value)


class J3DAnimationItem(PropertyGroup):
    # options=set() keeps the panel fields out of the keyframe context menu.
    name: StringProperty(name="Name", default="Animation",
                         update=_name_changed, options=set())
    display_name: StringProperty(
        name="Name", get=_animation_display_name_get,
        set=_animation_display_name_set, options=set())
    tooltip: StringProperty(get=_animation_tooltip_get, options=set())
    frame_start: IntProperty(name="Start", default=0, update=_range_changed,
                             options=set())
    frame_end: IntProperty(name="End", default=0, update=_range_changed,
                           options=set())
    loop_mode: EnumProperty(name="Loop Mode", items=LOOP_ENUM_ITEMS,
                            default="ONCE", update=_loop_changed, options=set())
    tracks: CollectionProperty(type=J3DAnimationTrack)

    # Legacy fields, migrated by ``migrate_registry``.
    armature_action: StringProperty()
    shape_actions: CollectionProperty(type=J3DShapeActionItem)


class J3DAnimationRegistry(PropertyGroup):
    animations: CollectionProperty(type=J3DAnimationItem)
    active_index: IntProperty(default=0, min=0, update=_active_changed,
                              options=set())


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _draw_prop_row(layout, data, prop, label, factor=0.3):
    """Label + property field."""
    row = layout.split(factor=factor)
    row.alignment = "RIGHT"
    row.label(text=label)
    row.prop(data, prop, text="")


def _animation_format_units(data):
    """Content-based width for the format icon column.
    """
    entries = getattr(data, "animations", None)

    if not entries:
        return 1.2

    signature = tuple((int(entry.frame_start), int(entry.frame_end),
                       len(entry.tracks)) for entry in entries)
    cache_key = data.as_pointer() if data is not None else 0
    cached = _COLUMN_WIDTHS.get(cache_key)

    if cached is not None and cached[0] == signature:
        return cached[1]

    most_formats = max(
        sum(1 for fmt in FORMAT_ICONS if entry_has_format(entry, fmt))
        for entry in entries)
    format_units = max(1.2, 1.15 * most_formats)

    if len(_COLUMN_WIDTHS) > 8:
        _COLUMN_WIDTHS.clear()

    _COLUMN_WIDTHS[cache_key] = (signature, format_units)
    return format_units


class BMD_UL_animations(UIList):
    bl_idname = "BMD_UL_animations"

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        entry = item
        row = layout.row(align=True)
        name_col = row.row(align=True)
        name_col.alert = animation_name_conflict(data, entry)
        name_col.label(text=entry_display_name(entry))

        duration = row.row(align=True)
        duration.alignment = "RIGHT"
        duration.ui_units_x = 2.5
        duration.label(text=f"{entry.frame_start}..{entry.frame_end}")

        formats = row.row(align=True)
        formats.alignment = "RIGHT"
        formats.ui_units_x = _animation_format_units(data)

        for fmt, icon_name in FORMAT_ICONS.items():
            if entry_has_format(entry, fmt):
                formats.label(text="", icon=icon_name)


class BMD_OT_animation_new(Operator):
    bl_idname = "bmd_shape_keys.animation_new"
    bl_label = "New Animation"
    bl_description = "Create an empty animation for the selected mesh or armature"
    bl_options = {"UNDO"}

    def execute(self, context):
        owner = context_owner(context)

        if owner is None:
            self.report({"ERROR"}, "Select a mesh or armature")
            return {"CANCELLED"}

        if owner.type == "MESH":
            keys = owner.data.shape_keys if owner.data is not None else None

            if keys is None or len(keys.key_blocks) < 2:
                self.report({"ERROR"}, "The mesh has no shape keys")
                return {"CANCELLED"}

        if create_animation(context, owner) is None:
            self.report({"ERROR"}, "Could not create an animation")
            return {"CANCELLED"}

        return {"FINISHED"}




class BMD_OT_animation_track_remove(Operator):
    bl_idname = "bmd_shape_keys.animation_track_remove"
    bl_label = "Remove Animation Data"
    bl_description = "Remove this track's animation data from the active animation"
    bl_options = {"UNDO"}

    entry_name: StringProperty()
    format: StringProperty()
    target: StringProperty()

    def execute(self, context):
        owner = context_owner(context)
        registry = registry_for(owner)
        if registry is None:
            self.report({"ERROR"}, "Select a mesh or armature")
            return {"CANCELLED"}
        entry = find_animation(registry, self.entry_name) or _active_entry(registry)
        if entry is None or not remove_animation_track(
                context, owner, entry, self.format, self.target):
            self.report({"ERROR"}, "Could not remove this animation data")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_animation_delete(Operator):
    bl_idname = "bmd_shape_keys.animation_delete"
    bl_label = "Delete Animation"
    bl_description = "Delete the active animation and its actions"
    bl_options = {"UNDO"}

    def execute(self, context):
        owner = context_owner(context)
        registry = registry_for(owner)

        if registry is None:
            self.report({"ERROR"}, "Select a mesh or armature")
            return {"CANCELLED"}

        entry = _active_entry(registry)

        if entry is None or not delete_animation(context, owner, entry):
            self.report({"ERROR"}, "No animation to delete")
            return {"CANCELLED"}

        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Scan / default animation
# ---------------------------------------------------------------------------

def _is_bone_action(action):
    try:
        return any("pose.bones[" in curve.data_path
                   for curve in action.fcurves)
    except Exception:
        return False


def _action_belongs_to(action, owner):
    if action is None or owner is None:
        return False

    animation_data = owner.animation_data

    if animation_data is not None and animation_data.action is action:
        return True

    stored = action.get("j3d_owner")

    if stored:
        return str(stored) == owner.name

    slots = list(getattr(action, "slots", ()))

    if not slots:
        return True

    identifier = f"OB{owner.name}"
    legacy = False

    for slot in slots:
        if slot.target_id_type == "OBJECT" and slot.identifier == identifier:
            return True

        if (slot.identifier in {"OBLegacy Slot", "XXLegacy Slot"}
                or slot.target_id_type == "UNSPECIFIED"):
            legacy = True

    if legacy:
        armatures = [obj for obj in bpy.data.objects
                     if obj.type == "ARMATURE"]
        return len(armatures) == 1 and armatures[0] is owner

    return False


def _action_range(action):
    start, end = action.frame_range
    start = int(math.floor(start))
    end = int(math.ceil(end))
    # Imported actions store the last played frame; their F-curves may extend
    # one frame further to keep the loop closing key outside the clip range.
    stored = action.get("bmd_duration")
    if stored is not None:
        try:
            end = int(stored)
        except (TypeError, ValueError):
            pass
    return start, max(start, end)


def _scan_entry_name(registry, action):
    """Return the clip name for an action found while scanning."""
    name = action.get("j3d_animation_name")

    if name:
        return str(name)

    source = action.get("bmd_source")

    if source:
        return os.path.splitext(os.path.basename(str(source)))[0]

    # Unregistered actions: the first one forms the default "animation" clip.
    if not registry.animations:
        return "animation"

    return action.name


def scan_actions(context, owner, select=True):
    """Add existing armature and shape-key actions to the registry."""
    global _SYNCING, _LAST_SYNC

    if owner is None or not bc.is_bmd_object(owner):
        return 0

    registry = registry_for(owner)

    if registry is None:
        return 0

    repair_registry_targets(owner)

    _LAST_SYNC = None
    migrate_registry(owner)
    ensure_default_animation(context, owner, select=False)
    count = 0
    had_entries = bool(registry.animations)

    if owner.type == "ARMATURE":
        for action in bpy.data.actions:
            if not _has_keys(action):
                continue

            if not _is_bone_action(action):
                continue

            if not _action_belongs_to(action, owner):
                continue

            name = _scan_entry_name(registry, action)
            entry = find_animation(registry, name)

            if entry is None:
                start, end = _action_range(action)
                entry = _new_entry(registry, name, start, end,
                                   loop_mode_name(action))

            _set_track(entry, FORMAT_BCK, owner.name, action.name)
            action.use_fake_user = True
            _tag_action(action, FORMAT_BCK, owner.name, entry.name)

            count += 1

        meshes = [obj for obj in bpy.data.objects
                  if obj.type == "MESH" and bc.target_armature(obj) is owner]
    elif owner.type == "MESH":
        meshes = [owner]
    else:
        meshes = []

    for mesh in meshes:
        keys = _shape_keys(mesh)

        if keys is None:
            continue

        for action in blk_export._shape_key_actions(keys):
            if not _has_keys(action):
                continue

            name = _scan_entry_name(registry, action)
            entry = find_animation(registry, name)

            if entry is None:
                start, end = _action_range(action)
                entry = _new_entry(registry, name, start, end,
                                   loop_mode_name(action))

            _set_track(entry, FORMAT_BLK, mesh.name, action.name)
            action.use_fake_user = True
            _tag_action(action, FORMAT_BLK, mesh.name, entry.name)

            count += 1

    for fmt, target, _action_owner, action in _format_targets(owner):
        if (fmt not in MATERIAL_FORMATS or action is None
                or not _has_keys(action)):
            continue
        try:
            curves = list(action.fcurves)
        except Exception:
            continue
        if not any(bc.material_curve_format(curve.data_path) == fmt
                   for curve in curves):
            continue

        name = _scan_entry_name(registry, action)
        entry = find_animation(registry, name)

        if entry is None:
            start, end = _action_range(action)
            entry = _new_entry(registry, name, start, end,
                               loop_mode_name(action))

        _set_track(entry, fmt, target, action.name)
        action.use_fake_user = True
        _tag_action(action, fmt, target, entry.name)
        try:
            material = bpy.data.materials.get(target)
            if fmt == FORMAT_BTP:
                from . import btp_preview
                btp_preview.set_step_interpolation(action)
                if material is not None:
                    btp_preview.sync_material_track_fields(material)
            elif fmt == FORMAT_BRK:
                from . import brk_preview
                if material is not None:
                    brk_preview.prepare_material(material, keep_holds=True)
                    brk_preview.sync_material_track_fields(material)
            elif fmt == FORMAT_BTK:
                from . import btk_preview
                if material is not None:
                    btk_preview.prepare_material(material, keep_holds=True)
                    btk_preview.sync_material_track_fields(material)
            else:
                from . import bpk_preview
                if material is not None:
                    bpk_preview.prepare_material(material, keep_holds=True)
                    bpk_preview.sync_material_track_fields(material)
        except Exception:
            pass
        count += 1

    sort_animations(registry)

    if count and not had_entries and registry.animations:
        _SYNCING = True

        try:
            registry.active_index = 0
        finally:
            _SYNCING = False

    return count


def ensure_default_animation(context, owner, select=True):
    """Create an ``animation`` entry for the active, unregistered actions."""
    migrate_registry(owner)
    registry = registry_for(owner)

    if registry is None or registry.animations:
        return None

    targets = [
        (fmt, target, action)
        for fmt, target, _action_owner, action in _format_targets(owner)
        if _has_keys(action)
    ]

    if not targets:
        return None

    # Old imported actions keep their file-derived names for scan_actions().
    if any(action.get("bmd_source") for _fmt, _target, action in targets):
        return None

    entry = _new_entry(registry, "animation", _action_range(targets[0][2])[0],
                       _action_range(targets[0][2])[1],
                       loop_mode_name(targets[0][2]))

    for fmt, target, action in targets:
        action_name = _set_action_name(action, entry, registry, fmt, target)
        _set_track(entry, fmt, target, action_name)
        action.use_fake_user = True
        _tag_action(action, fmt, target, entry.name)

    if select:
        _select_entry(registry, entry)

    return entry


def _tag_redraw():
    screen = getattr(bpy.context, "screen", None)

    if screen is None:
        return

    for area in screen.areas:
        if area.type == "VIEW_3D":
            area.tag_redraw()


# ---------------------------------------------------------------------------
# Lazy track attachment
# ---------------------------------------------------------------------------

def _match_registry_item(name, items, properties=()):
    """Find an owner object/material whose base name matches *name*."""
    base = bc.strip_blender_suffix(str(name))
    for item in items:
        names = [item.name]
        names.extend(str(item.get(prop) or "") for prop in properties)
        if any(candidate and bc.strip_blender_suffix(candidate) == base
               for candidate in names):
            return item
    return None


def _match_material_copy(name, materials):
    """Material on this owner that is a copy of exactly *name*.

    Unlike `_match_registry_item` this does not fall back to the base name, so a
    material assigned from another model cannot capture the track of the same
    base name that originally belonged to this owner.
    """
    name = str(name)
    for material in materials:
        if material.name == name:
            return material
        if str(material.get("bmd_name") or "") == name:
            return material
        if str(material.get(bc.MATERIAL_COPY_OF_PROP) or "") == name:
            return material
    return None


def _copy_registry_actions(registry, owner):
    """Give a duplicated registry its own action datablocks."""
    copies = {}
    for entry in registry.animations:
        for track in entry.tracks:
            old = _track_action(track)
            if old is None:
                continue
            key = old.as_pointer()
            new = copies.get(key)
            if new is None:
                new = old.copy()
                new.use_fake_user = True
                new.name = _unique_action_name(entry.name, track.format, new,
                                               track.target)
                for meta in ("j3d_owner", "j3d_mesh", "j3d_material",
                             "j3d_animation_name"):
                    if meta in new:
                        del new[meta]
                copies[key] = new
            _tag_action(new, track.format, track.target, entry.name)
            track.action_name = new.name
            action_owner = _format_owner(track.format, track.target)
            animation_data = (getattr(action_owner, "animation_data", None)
                              if action_owner is not None else None)
            if animation_data is not None and animation_data.action is old:
                try:
                    animation_data.action = new
                except Exception:
                    pass
    return bool(copies)


def repair_registry_targets(owner):
    """Retarget tracks copied with a duplicated armature/mesh.

    Blender copies the registry and its track target names, but the duplicated
    objects and materials get ``.001`` names.  Without this pass activating a
    clip on the copy would assign actions to the original objects.  The copied
    registry also gets its own action datablocks so editing one model does not
    change the other.
    """
    registry = registry_for(owner)
    if registry is None:
        return False

    meshes = _owner_meshes(owner)
    mesh_names = {mesh.name for mesh in meshes}
    materials = []
    seen = set()
    for mesh in meshes:
        for slot in mesh.material_slots:
            material = slot.material
            if material is None or material.name in seen:
                continue
            seen.add(material.name)
            materials.append(material)

    changed = False
    copied = False
    for entry in registry.animations:
        for track in entry.tracks:
            if track.format == FORMAT_BCK:
                if owner.type == "ARMATURE" and track.target != owner.name:
                    original = bpy.data.objects.get(track.target)
                    if original is not None and original is not owner:
                        copied = True
                    track.target = owner.name
                    changed = True
            elif track.format == FORMAT_BLK:
                if not meshes or track.target in mesh_names:
                    continue
                original = bpy.data.objects.get(track.target)
                if original is not None and original not in meshes:
                    copied = True
                target = _match_registry_item(track.target, meshes)
                if target is None and len(meshes) == 1:
                    target = meshes[0]
                if target is not None:
                    track.target = target.name
                    changed = True
            elif track.format in MATERIAL_FORMATS:
                if track.target in seen:
                    continue
                # Only follow a real duplicate of this material.  A material
                # assigned from another model (or the per-model copy made for
                # that assignment) must not take over this track, and it must
                # not make the registry look duplicated: that would copy every
                # action of the model and swap its armature action.
                target = _match_material_copy(track.target, materials)
                if target is not None:
                    track.target = target.name
                    changed = True
    if copied:
        _copy_registry_actions(registry, owner)
    return changed


def _attach_active_actions(entry, owner, registry):
    changed = False

    for fmt, target, _action_owner, action in _format_targets(owner):
        if not _has_keys(action):
            continue

        if _action_used_elsewhere(registry, action.name, exclude=entry):
            continue

        if not action.use_fake_user:
            action.use_fake_user = True

        _tag_action(action, fmt, target, entry.name)

        track = _track_for(entry, fmt, target)

        if track is None or track.action_name != action.name:
            action_name = _set_action_name(action, entry, registry, fmt,
                                           target)

            if track is None:
                _set_track(entry, fmt, target, action_name)
                changed = True
            elif track.action_name != action_name:
                track.action_name = action_name
                changed = True

            if fmt == FORMAT_BTP:
                try:
                    from . import btp_preview
                    btp_preview.set_step_interpolation(action)
                    if action_owner is not None:
                        btp_preview.sync_material_track_fields(action_owner)
                except Exception:
                    pass
            elif fmt == FORMAT_BPK:
                try:
                    from . import bpk_preview
                    if action_owner is not None:
                        bpk_preview.prepare_material(action_owner)
                        bpk_preview.sync_material_track_fields(action_owner)
                except Exception:
                    pass
            elif fmt == FORMAT_BRK:
                try:
                    from . import brk_preview
                    if action_owner is not None:
                        brk_preview.prepare_material(action_owner)
                        brk_preview.sync_material_track_fields(action_owner)
                except Exception:
                    pass
            elif fmt == FORMAT_BTK:
                try:
                    from . import btk_preview
                    if action_owner is not None:
                        btk_preview.prepare_material(action_owner)
                        btk_preview.sync_material_track_fields(action_owner)
                except Exception:
                    pass

    return changed


def _sync_active_entry():
    global _SYNC_SCHEDULED, _LAST_SYNC, _LAST_TARGET

    _SYNC_SCHEDULED = False
    context = bpy.context
    owner = context_owner(context)
    target = owner.as_pointer() if owner is not None else 0
    target_changed = target != _LAST_TARGET
    _LAST_TARGET = target
    registry = registry_for(owner)

    if registry is None:
        _LAST_SYNC = None
        return None

    if repair_registry_targets(owner):
        _tag_redraw()

    if not registry.animations:
        if ensure_default_animation(context, owner, select=False) is None:
            _LAST_SYNC = None
            return None

        _LAST_SYNC = None
        _tag_redraw()

    entry = _active_entry(registry)

    if entry is None:
        _LAST_SYNC = None
        return None

    signature = (
        owner.name,
        tuple((fmt, target, action.name if action else None,
               _has_keys(action))
              for fmt, target, _action_owner, action
              in _format_targets(owner)),
    )

    if signature == _LAST_SYNC:
        if target_changed:
            _apply_range(context, entry, set_frame=False)
        return None

    _LAST_SYNC = signature
    _attach_active_actions(entry, owner, registry)

    if _prune_tracks(entry, registry, owner, remove_actions=False):
        _tag_redraw()

    # Switching to another mesh/armature applies that target's active clip range.
    if target_changed:
        _apply_range(context, entry, set_frame=False)

    return None


def _schedule_sync():
    """Queue ``_sync_active_entry`` once, outside the current evaluation."""
    global _SYNC_SCHEDULED

    if _SYNCING:
        return

    if _SYNC_SCHEDULED and not bpy.app.timers.is_registered(_sync_active_entry):
        _SYNC_SCHEDULED = False

    if _SYNC_SCHEDULED:
        return

    _SYNC_SCHEDULED = True
    bpy.app.timers.register(_sync_active_entry, first_interval=0.05)


@bpy.app.handlers.persistent
def _depsgraph_update_post(_scene, _depsgraph):
    # Playback preview handlers rewrite node values every frame.  Recomputing
    # the registry signature for those updates is wasted work: the frame
    # handler already notices an active-owner switch while playing.
    if bc.animation_playing():
        return
    _schedule_sync()


@bpy.app.handlers.persistent
def _frame_change_post(_scene, _depsgraph=None):
    # Animation playback changes the frame without running the depsgraph update
    # handlers, so switching the active armature/mesh mid-playback was only
    # noticed when the selection change happened to tag the depsgraph.  Only
    # schedule the sync when the active owner actually changed: the timer would
    # otherwise recompute the whole action signature on every played frame.
    owner = context_owner(bpy.context)
    target = owner.as_pointer() if owner is not None else 0

    if target == _LAST_TARGET:
        return

    _schedule_sync()


@bpy.app.handlers.persistent
def _load_post_ensure_animations(*_args):
    global _SYNC_SCHEDULED, _LAST_SYNC, _LAST_TARGET

    _SYNC_SCHEDULED = False
    _LAST_SYNC = None
    _LAST_TARGET = None

    # Python handlers are dropped on file load unless persistent; re-attach
    # in case this module was registered by an older build or a reload.
    if _depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_post)

    if _frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_frame_change_post)

    context = bpy.context

    for obj in bpy.data.objects:
        if not bc.is_bmd_object(obj):
            continue

        if obj.type == "ARMATURE":
            scan_actions(context, obj, select=False)
        elif obj.type == "MESH" and bc.target_armature(obj) is None:
            scan_actions(context, obj, select=False)


def _scan_all_registries():
    """Scan and migrate after enabling the addon on an already open scene."""
    try:
        _load_post_ensure_animations()
        _tag_redraw()
    except Exception:
        pass

    return None


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_properties():
    global _LAST_SYNC, _LAST_TARGET, _SYNC_SCHEDULED

    _LAST_SYNC = None
    _LAST_TARGET = None
    _SYNC_SCHEDULED = False
    bpy.types.Object.j3d_animations = PointerProperty(
        type=J3DAnimationRegistry)

    if _load_post_ensure_animations not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post_ensure_animations)

    if _depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_post)

    if _frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_frame_change_post)

    if not bpy.app.timers.is_registered(_scan_all_registries):
        bpy.app.timers.register(_scan_all_registries, first_interval=0.5)


def unregister_properties():
    global _LAST_SYNC, _LAST_TARGET, _SYNC_SCHEDULED

    _LAST_SYNC = None
    _LAST_TARGET = None
    _SYNC_SCHEDULED = False
    _SORT_PENDING.clear()

    try:
        if bpy.app.timers.is_registered(_sync_active_entry):
            bpy.app.timers.unregister(_sync_active_entry)
    except Exception:
        pass

    if hasattr(bpy.types.Object, "j3d_animations"):
        del bpy.types.Object.j3d_animations

    try:
        if bpy.app.timers.is_registered(_scan_all_registries):
            bpy.app.timers.unregister(_scan_all_registries)
    except Exception:
        pass

    try:
        bpy.app.handlers.load_post.remove(_load_post_ensure_animations)
    except ValueError:
        pass

    try:
        bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_update_post)
    except ValueError:
        pass

    try:
        bpy.app.handlers.frame_change_post.remove(_frame_change_post)
    except ValueError:
        pass


CLASSES = (
    J3DShapeActionItem,
    J3DAnimationTrack,
    J3DAnimationItem,
    J3DAnimationRegistry,
    BMD_UL_animations,
    BMD_OT_animation_new,
    BMD_OT_animation_track_remove,
    BMD_OT_animation_delete,
)
