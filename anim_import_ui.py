"""Unified import UI for J3D animations (``.bck`` and ``.blk``)."""

from __future__ import annotations

import os

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList
from bpy_extras.io_utils import ImportHelper

from . import animation_registry
from . import bck_import
from . import blender_common as bc
from . import blk_import
from . import bls_import
from . import bls_session
from . import bpk_import
from . import brk_import
from . import btk_import
from . import btp_import
from .j3d import anim, blk, bpk as bpk_data, brk as brk_data, btk as btk_data, btp as btp_data


MAX_ANIMATION_ROWS = 12

# Parsed files kept while the settings dialog is open:
# {normalized filepath: (kind, parsed object)}.
_ANIM_SESSION = {}
_SYNCING = False


def _animation_frame_end(animation):
    """Last played frame: loop length for loops, last index for ONCE."""
    end = int(animation.duration)
    if int(animation.loop_mode) in (anim.LOOP_LOOP, anim.LOOP_MIRROR_LOOP):
        end = max(0, end - 1)
    return end


def _get_settings(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    return getattr(scene, "bmd_anim_import_settings", None)


def _target_poll(_self, obj):
    if obj is None or obj.type not in {"MESH", "ARMATURE"}:
        return False

    if bc.is_bmd_object(obj):
        return True

    arm = bc.target_armature(obj) if obj.type == "MESH" else None
    return arm is not None and bc.is_bmd_object(arm)


def _has_kind(settings, kind):
    return any(item.kind == kind for item in settings.animations)


def _mesh_for_target(context, target):
    if target is None:
        return None

    if target.type == "MESH":
        return target

    if target.type == "ARMATURE":
        return blk_import._mesh_for_armature(context, target)

    return None


def _session_key(filepath):
    return os.path.normcase(os.path.abspath(filepath))


def _session_for(filepath):
    return _ANIM_SESSION.get(_session_key(filepath))


def _target_changed(self, context):
    settings = _get_settings(context)

    if settings is None:
        return

    settings.convert_units = bc.saved_convert_units(context, settings.target)
    mesh = _mesh_for_target(context, settings.target)
    source = mesh.get("bmd_bls_source", "") if mesh is not None else ""
    settings.bls_filepath = str(source) if source else ""
    _refresh(settings)


def _allow_fewer_changed(self, context):
    settings = _get_settings(context)

    if settings is not None:
        _refresh(settings)


def _bls_path_changed(self, context):
    settings = _get_settings(context)

    if settings is not None:
        _refresh(settings)


def _include_changed(self, context):
    """Refresh the warning counts when an animation checkbox changes."""
    if _SYNCING:
        return

    settings = _get_settings(context)

    if settings is not None:
        _refresh(settings)


def _convert_units_changed(self, context):
    """Remember the user's Convert Units choice across dialogs."""
    if _SYNCING:
        return

    bc.remember_convert_units(context, self.convert_units, self.target)


class BMD_ANIM_ImportItem(PropertyGroup):
    name: StringProperty()
    filepath: StringProperty(subtype="FILE_PATH")
    kind: StringProperty()  # "BCK" or "BLK"
    include: BoolProperty(
        name="Import", default=True, update=_include_changed,
        options=set())
    compatible: BoolProperty(default=True)
    already_imported: BoolProperty(default=False)
    status: StringProperty()
    status_icon: StringProperty(default="INFO")
    track_count: IntProperty()
    key_count: IntProperty()
    frame_start: IntProperty(default=0)
    frame_end: IntProperty()


class BMD_ANIM_ImportSettings(PropertyGroup):
    target: PointerProperty(
        name="Target",
        description="Mesh or armature that will receive the animations",
        type=bpy.types.Object,
        poll=_target_poll,
        update=_target_changed,
    )
    animations: CollectionProperty(type=BMD_ANIM_ImportItem)
    active_animation: IntProperty(default=0, min=0, options=set())
    convert_units: BoolProperty(
        name="Convert Units",
        description="Convert J3D units to Blender units (scale 0.01)",
        default=True,
        update=_convert_units_changed,
        options=set(),
    )
    allow_fewer_bck: BoolProperty(
        name="BCK: Allow fewer joints",
        description="Import BCK animations that animate only the first joints "
                    "of the armature",
        default=False,
        update=_allow_fewer_changed,
        options=set(),
    )
    bls_filepath: StringProperty(
        name="BLS File",
        description="BLS file used to name and fill the BLK tracks",
        subtype="NONE",
        update=_bls_path_changed,
        options=set(),
    )
    warning: StringProperty()
    mismatch: StringProperty()


class BMD_ANIM_UL_import_animations(UIList):
    bl_idname = "BMD_ANIM_UL_import_animations"

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag):
        row = layout.row(align=True)
        check = row.row()
        check.enabled = item.compatible
        check.prop(item, "include", text="")
        row.label(text=item.name)

        duration = row.row(align=True)
        duration.alignment = "LEFT"
        duration.ui_units_x = 3.2
        duration.label(text=str(item.frame_end - item.frame_start + 1))

        type_col = row.column()
        type_col.ui_units_x = 2.2
        type_col.alignment = "CENTER"
        type_col.label(text=item.kind)

        row.label(text=item.status, icon=item.status_icon)


def _action_source(action):
    """Normalized ``bmd_source`` of *action*, or an empty string."""
    if action is None:
        return ""

    source = action.get("bmd_source")

    if not source:
        return ""

    return os.path.normcase(bpy.path.abspath(str(source)))


def _file_source(filepath):
    return os.path.normcase(os.path.abspath(filepath)) if filepath else ""


def _target_track_actions(owner, fmt, target_name):
    """Actions registered in *owner*'s registry for this format and target."""
    registry = animation_registry.registry_for(owner)

    if registry is None:
        return []

    actions = []

    for entry in registry.animations:
        for track in entry.tracks:
            if track.format != fmt or track.target != target_name:
                continue

            action = bpy.data.actions.get(track.action_name)

            if action is not None:
                actions.append(action)

    return actions


def _already_imported_for_target(item, arm, mesh):
    """True when this file's action already exists on *this* target."""
    source = _file_source(item.filepath)

    if not source:
        return False

    if item.kind == "BCK":
        if arm is None:
            return False

        actions = _target_track_actions(arm, "BCK", arm.name)
        animation_data = arm.animation_data

        if animation_data is not None and animation_data.action is not None:
            actions.append(animation_data.action)
    elif item.kind in {"BTP", "BPK", "BRK", "BTK"}:
        owner = animation_registry.owner_for(arm or mesh)
        if owner is None:
            return False
        module = {"BTP": btp_import, "BPK": bpk_import,
                  "BRK": brk_import, "BTK": btk_import}[item.kind]
        return module.already_imported(owner, item.filepath)
    else:
        if mesh is None:
            return False

        actions = _target_track_actions(mesh, "BLK", mesh.name)
        shape_keys = mesh.data.shape_keys if mesh.data is not None else None
        animation_data = (shape_keys.animation_data
                          if shape_keys is not None else None)

        if animation_data is not None and animation_data.action is not None:
            actions.append(animation_data.action)

    stem = os.path.splitext(os.path.basename(item.filepath))[0].casefold()

    for action in actions:
        if _action_source(action) == source:
            return True

        if (not action.get("bmd_source")
                and action.name.casefold() == stem):
            return True

    return False


def _refresh(settings):
    global _SYNCING

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        _refresh_impl(settings)
    finally:
        _SYNCING = previous


def _refresh_impl(settings):
    """Update every animation status for the current target and BLS."""
    context = bpy.context
    target = settings.target
    arm = bck_import._armature_for(target)
    mesh = _mesh_for_target(context, target)
    has_bck = _has_kind(settings, "BCK")
    has_blk = _has_kind(settings, "BLK")
    settings.warning = ""
    settings.mismatch = ""

    joints = bck_import._armature_joint_count(arm) if arm is not None else 0
    bones_ok = arm is not None and bool(arm.data.bones) and joints > 0

    bls_path = settings.bls_filepath.strip()
    bls_session_obj = None
    bls_error = ""
    bls_keys = []
    bls_incompatible = []
    session_parts = []

    if has_blk and mesh is not None and bls_path:
        bls_session_obj, bls_error = blk_import._bls_session_for(mesh, bls_path)

    if has_blk and bls_session_obj is not None:
        file_entry = bls_session_obj.files[0]
        bls_keys = blk_import._animated_keys(file_entry)
        bls_incompatible = [key for key in bls_keys
                            if key.status == bls_session.INCOMPATIBLE]
        importable = [key for key in bls_keys
                      if key.status == bls_session.UNIQUE]
        duplicates = [key for key in bls_keys
                      if key.status == bls_session.DUPLICATE]
        conflicts = [key for key in bls_keys
                     if key.status == bls_session.CONFLICT]

        if importable:
            session_parts.append(f"{len(importable)} missing key(s) will be "
                                 "imported from BLS")

            if duplicates:
                session_parts.append(f"{len(duplicates)} duplicate(s) skipped")

            if conflicts:
                session_parts.append(f"{len(conflicts)} conflict(s) skipped")

    shape_keys = (mesh.data.shape_keys
                  if mesh is not None and mesh.data is not None else None)
    order_key_count = len(list(shape_keys.key_blocks)[1:]) if shape_keys else 0
    key_count = len(bls_keys) if bls_session_obj is not None else order_key_count
    incompatible = 0
    # Keep manual checkbox choices across refreshes, but check animations that
    # just became compatible (for example after enabling "BCK: Allow fewer
    # tracks") and leave incompatible entries unchecked.
    previous = {
        item.filepath: (item.compatible, item.include, item.already_imported)
        for item in settings.animations
    }

    def restore_include(entry):
        was_compatible, was_include, _was_imported = previous.get(
            entry.filepath, (False, True, False))

        if not was_compatible:
            entry.include = True
        else:
            entry.include = was_include

    for item in settings.animations:
        item.compatible = False
        item.include = False
        item.already_imported = False
        item.status = ""
        item.status_icon = "ERROR"

        if item.kind == "BCK":
            if target is None:
                item.status = "No target"
                incompatible += 1
                continue

            if arm is None:
                item.status = "Target has no armature"
                incompatible += 1
                continue

            if not bones_ok:
                item.status = "No J3D joint data"
                incompatible += 1
                continue

            if item.track_count <= 0:
                item.status = "No joints"
                incompatible += 1
                continue

            if item.track_count > joints:
                item.status = (f"Incompatible: {item.track_count} joints vs "
                               f"{joints} bone(s)")
                incompatible += 1
                continue

            if item.track_count < joints and not settings.allow_fewer_bck:
                item.status = (f"Incompatible: {item.track_count} joints vs "
                               f"{joints} bone(s)")
                incompatible += 1
                continue

            item.compatible = True
            restore_include(item)

            if item.track_count < joints:
                item.status = f"OK: {item.track_count} of {joints} joints"
            else:
                item.status = f"OK: {joints} joints"

            item.status_icon = "CHECKMARK"

            if _already_imported_for_target(item, arm, mesh):
                _was_imported = previous.get(
                    item.filepath, (False, True, False))[2]
                item.status = "Already imported"
                item.status_icon = "INFO"
                item.already_imported = True

                if not _was_imported:
                    item.include = False
        elif item.kind in {"BTP", "BPK", "BRK", "BTK"}:
            if target is None:
                item.status = "No target"
                incompatible += 1
                continue

            owner = animation_registry.owner_for(target) or target
            session_item = _session_for(item.filepath)
            animation = session_item[1] if session_item is not None else None

            if (owner is None or not bc.is_bmd_object(owner)
                    or animation is None):
                item.status = "No BMD target"
                incompatible += 1
                continue

            module = {"BTP": btp_import, "BPK": bpk_import,
                      "BRK": brk_import, "BTK": btk_import}[item.kind]
            missing = module.missing_materials(owner, animation)
            if item.kind == "BRK":
                item.track_count = (len(animation.register)
                                    + len(animation.konst))
            else:
                item.track_count = len(animation.entries)

            if item.track_count == 0:
                item.status = "No material tracks"
                incompatible += 1
                continue

            if missing:
                item.status = (f"Incompatible: {len(missing)} material(s) "
                               "not in target")
                incompatible += 1
                continue

            item.compatible = True
            restore_include(item)
            item.status = f"OK: {item.track_count} material(s)"
            item.status_icon = "CHECKMARK"

            if _already_imported_for_target(item, arm, mesh):
                _was_imported = previous.get(
                    item.filepath, (False, True, False))[2]
                item.status = "Already imported"
                item.status_icon = "INFO"
                item.already_imported = True

                if not _was_imported:
                    item.include = False
        else:
            if target is None:
                item.status = "No target"
                incompatible += 1
                continue

            if mesh is None:
                item.status = "No target mesh"
                incompatible += 1
                continue

            item.key_count = key_count

            if item.track_count == 0:
                item.status = "No tracks"
                incompatible += 1
                continue

            if bls_session_obj is not None:
                if item.track_count != key_count:
                    item.status = (f"Incompatible: {item.track_count} tracks "
                                   f"vs {key_count} BLS keys")
                    incompatible += 1
                    continue

                if bls_incompatible:
                    item.status = (f"Incompatible: {len(bls_incompatible)} BLS "
                                   "key(s) do not fit this mesh")
                    incompatible += 1
                    continue

                item.compatible = True
                restore_include(item)
                item.status = f"OK: {item.track_count} tracks"
            else:
                if item.track_count > key_count:
                    item.status = (f"Incompatible: {item.track_count} tracks "
                                   f"vs {key_count} shape keys")
                    incompatible += 1
                    continue

                item.compatible = True
                restore_include(item)

                if item.track_count < key_count:
                    item.status = (f"OK: {item.track_count} of {key_count} "
                                   "tracks, by order")
                else:
                    item.status = f"OK: {item.track_count} tracks, by order"

            item.status_icon = "CHECKMARK"

            if _already_imported_for_target(item, arm, mesh):
                _was_imported = previous.get(
                    item.filepath, (False, True, False))[2]
                item.status = "Already imported"
                item.status_icon = "INFO"
                item.already_imported = True

                if not _was_imported:
                    item.include = False

    included_blk = sum(
        1 for item in settings.animations
        if item.kind == "BLK" and item.compatible and item.include)

    if bls_session_obj is not None:
        settings.warning = "; ".join(session_parts)
    elif not bls_path:
        if included_blk:
            settings.warning = ("No BLS file selected; using shape key order "
                                f"for {included_blk} animation(s)")
    elif bls_error:
        if included_blk:
            settings.warning = (f"{bls_error}; using shape key order for "
                                f"{included_blk} animation(s)")
        else:
            settings.warning = bls_error

    if incompatible:
        settings.mismatch = (f"{incompatible} animation(s) do not match the "
                             "target")


def _populate(settings, parsed):
    global _SYNCING

    previous = _SYNCING
    _SYNCING = True

    try:
        settings.animations.clear()

        for filepath, kind, animation in parsed:
            item = settings.animations.add()
            item.name = os.path.basename(filepath)
            item.filepath = filepath
            item.kind = kind
            item.include = True

            if kind == "BCK":
                item.track_count = len(animation.tracks)
            elif kind == "BRK":
                item.track_count = (len(animation.register)
                                    + len(animation.konst))
            elif kind in {"BTP", "BPK", "BTK"}:
                item.track_count = len(animation.entries)
            else:
                item.track_count = max(0, len(animation.tracks) - 1)

            if kind in {"BCK", "BLK"}:
                item.frame_end = _animation_frame_end(animation)
            elif kind == "BTP":
                item.frame_end = int(btp_data.frame_end(animation))
            elif kind == "BRK":
                item.frame_end = int(brk_data.frame_end(animation))
            elif kind == "BTK":
                item.frame_end = int(btk_data.frame_end(animation))
            else:
                item.frame_end = int(bpk_data.frame_end(animation))

        settings.active_animation = 0
    finally:
        _SYNCING = previous


def _is_relevant_target(context, obj, has_bck, has_blk, has_btp=False,
                        has_bpk=False, has_brk=False, has_btk=False):
    if obj is None or obj.type not in {"MESH", "ARMATURE"}:
        return False

    if has_bck:
        arm = bck_import._armature_for(obj)

        if arm is not None and bck_import._armature_joint_count(arm) > 0:
            return True

    if has_blk:
        mesh = _mesh_for_target(context, obj)

        if (mesh is not None and mesh.data is not None
                and mesh.data.shape_keys is not None):
            return True

    if has_btp or has_bpk or has_brk or has_btk:
        owner = animation_registry.owner_for(obj)
        if owner is not None and bc.is_bmd_object(owner):
            return True

    return False


def _choose_target(context, parsed, selected):
    has_bck = any(item[1] == "BCK" for item in parsed)
    has_blk = any(item[1] == "BLK" for item in parsed)
    has_btp = any(item[1] == "BTP" for item in parsed)
    has_bpk = any(item[1] == "BPK" for item in parsed)
    has_brk = any(item[1] == "BRK" for item in parsed)
    has_btk = any(item[1] == "BTK" for item in parsed)

    if _is_relevant_target(context, selected, has_bck, has_blk, has_btp,
                           has_bpk, has_brk, has_btk):
        return selected

    bck_items = [item for item in parsed if item[1] == "BCK"]

    if bck_items:
        joint_count = max(len(item[2].tracks) for item in bck_items)
        target = bck_import.find_compatible_target(context, joint_count)

        if target is not None:
            return target

    blk_items = [item for item in parsed if item[1] == "BLK"]

    if blk_items:
        counts = [max(0, len(item[2].tracks) - 1) for item in blk_items]
        track_count = max(set(counts), key=counts.count)
        return blk_import.find_compatible_mesh(
            context, track_count, blk_import._selected_mesh(context))

    btp_items = [item for item in parsed if item[1] == "BTP"]
    if btp_items:
        owner = btp_import.find_compatible_owner(
            context, [item[2] for item in btp_items])
        if owner is not None:
            return owner

    bpk_items = [item for item in parsed if item[1] == "BPK"]
    if bpk_items:
        return bpk_import.find_compatible_owner(
            context, [item[2] for item in bpk_items])

    brk_items = [item for item in parsed if item[1] == "BRK"]
    if brk_items:
        return brk_import.find_compatible_owner(
            context, [item[2] for item in brk_items])

    btk_items = [item for item in parsed if item[1] == "BTK"]
    if btk_items:
        return btk_import.find_compatible_owner(
            context, [item[2] for item in btk_items])

    return None


def begin_import(context, paths, operator):
    """Parse BCK/BLK/BTP/BPK/BRK/BTK files and open the unified import dialog."""
    global _ANIM_SESSION

    parsed = []

    for filepath in paths:
        extension = os.path.splitext(filepath)[1].lower()

        try:
            if extension == ".bck":
                with open(filepath, "rb") as file:
                    animation = anim.parse_bck(file.read())

                parsed.append((filepath, "BCK", animation))
            elif extension == ".blk":
                with open(filepath, "rb") as file:
                    animation = blk.parse_blk(file.read())

                parsed.append((filepath, "BLK", animation))
            elif extension == ".btp":
                with open(filepath, "rb") as file:
                    animation = btp_data.parse_btp(file.read())

                parsed.append((filepath, "BTP", animation))
            elif extension == ".bpk":
                with open(filepath, "rb") as file:
                    animation = bpk_data.parse_bpk(file.read())

                parsed.append((filepath, "BPK", animation))
            elif extension == ".brk":
                with open(filepath, "rb") as file:
                    animation = brk_data.parse_brk(file.read())

                parsed.append((filepath, "BRK", animation))
            elif extension == ".btk":
                with open(filepath, "rb") as file:
                    animation = btk_data.parse_btk(file.read())

                parsed.append((filepath, "BTK", animation))
            else:
                operator.report(
                    {"WARNING"},
                    f"Unsupported animation file: {os.path.basename(filepath)}")
        except Exception as exc:
            operator.report(
                {"ERROR"},
                f"Could not read {os.path.basename(filepath)}: {exc}")

    if not parsed:
        operator.report(
            {"ERROR"},
            "No BCK, BLK, BTP, BPK, BRK or BTK animations could be read")
        return {"CANCELLED"}

    parsed.sort(key=lambda item: os.path.basename(item[0]).casefold())

    settings = _get_settings(context)

    if settings is None:
        operator.report({"ERROR"}, "Animation import settings are unavailable")
        return {"CANCELLED"}

    _ANIM_SESSION = {_session_key(filepath): (kind, animation)
                     for filepath, kind, animation in parsed}

    selected = context.active_object
    target = _choose_target(context, parsed, selected)
    settings.target = target
    settings.convert_units = bc.saved_convert_units(context, target)
    mesh = _mesh_for_target(context, target)
    source = mesh.get("bmd_bls_source", "") if mesh is not None else ""
    settings.bls_filepath = str(source) if source else ""

    _populate(settings, parsed)
    _refresh(settings)

    bpy.app.timers.register(_open_settings_dialog, first_interval=0.05)
    return {"FINISHED"}


def _folder_child(parent, name):
    """Existing folder *name* inside *parent* (case-insensitive), or None."""
    candidate = os.path.join(parent, name)
    if os.path.isdir(candidate):
        return candidate
    try:
        for child in os.listdir(parent):
            if child.casefold() != name.casefold():
                continue
            path = os.path.join(parent, child)
            if os.path.isdir(path):
                return path
    except OSError:
        pass
    return None


def _bmd_animation_folders(bmd_path, extension):
    """BMD folder plus the sibling/sub animation folder for one format."""
    bmd_dir = os.path.dirname(os.path.abspath(bmd_path))
    parent = os.path.dirname(bmd_dir)
    folders, seen = [], set()
    for folder in (bmd_dir, _folder_child(parent, extension),
                   _folder_child(bmd_dir, extension)):
        if not folder:
            continue
        key = _session_key(folder)
        if key in seen:
            continue
        seen.add(key)
        folders.append(folder)
    return folders


def _animation_files(folders, extension):
    paths, seen = [], set()
    for folder in folders:
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            if not name.casefold().endswith(extension):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            key = _session_key(path)
            if key in seen:
                continue
            seen.add(key)
            paths.append(path)
    return paths


def _bck_skeleton_usable(arm):
    """False for single-joint placeholders that cannot own a BCK.

    A static prop often has one bone named after the mesh or the generic
    ``world_root`` joint. A custom bone name still allows BCKs, because
    that joint may be animated.
    """
    if arm is None or arm.type != "ARMATURE":
        return False
    bones = list(arm.data.bones)
    if not bones:
        return False
    if len(bones) != 1:
        return True
    bone_name = bc.strip_blender_suffix(bones[0].name).casefold()
    if bone_name == "world_root":
        return False
    mesh_names = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or bc.target_armature(obj) is not arm:
            continue
        mesh_names.add(bc.strip_blender_suffix(obj.name).casefold())
        if obj.data is not None:
            mesh_names.add(bc.strip_blender_suffix(obj.data.name).casefold())
    return bone_name not in mesh_names


def import_animations_for_bmd(context, arm, bmd_path, scale=0.01, report=None,
                              bls_ok=False):
    """Import BCK/BTP/BPK/BRK/BTK (and BLK when BLS keys exist) next to a BMD.

    The BMD folder and the sibling ``bck`` / ``blk`` / ``btp`` / ``bpk`` /
    ``brk`` / ``btk`` folders are scanned separately for each format.  No
    dialog is opened; files that cannot be read are skipped with a warning.
    """
    if arm is None or arm.type != "ARMATURE":
        return 0

    mesh = _mesh_for_target(context, arm)
    owner = animation_registry.owner_for(arm) or arm
    joints = bck_import._armature_joint_count(arm)
    imported = 0
    registries = {}

    def failed(path, exc):
        if report:
            report({"WARNING"}, f"{os.path.basename(path)}: {exc}")

    def loop_name(mode):
        try:
            return anim.LOOP_NAMES[int(mode)]
        except (IndexError, TypeError, ValueError):
            return "ONCE"

    def base_name(path):
        return os.path.splitext(os.path.basename(path))[0]

    # Parse every candidate once and determine compatibility once.  The files
    # are grouped by clip name before anything is imported, so a rejected
    # BCK/BLK also suppresses the material animation of that same clip.
    candidates = []
    available_materials = btp_import.material_map(owner)
    bck_usable = _bck_skeleton_usable(arm)

    for path in _animation_files(_bmd_animation_folders(bmd_path, "bck"),
                                 ".bck"):
        try:
            with open(path, "rb") as file:
                animation = anim.parse_bck(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        candidates.append({
            "path": path,
            "format": "BCK",
            "animation": animation,
            "base": base_name(path),
            "frame_end": _animation_frame_end(animation),
            "loop": loop_name(animation.loop_mode),
            "compatible": (bck_usable and joints > 0
                           and len(animation.tracks) == joints),
        })

    shape_keys = (mesh.data.shape_keys
                  if mesh is not None and mesh.data is not None else None)
    key_names = ([block.name for block in shape_keys.key_blocks[1:]]
                 if shape_keys else [])

    for path in _animation_files(_bmd_animation_folders(bmd_path, "blk"),
                                 ".blk"):
        try:
            with open(path, "rb") as file:
                animation = blk.parse_blk(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        mapping, used = [], set()
        for index in range(1, len(animation.tracks)):
            if index - 1 >= len(key_names):
                break
            name = key_names[index - 1]
            if not name or name in used:
                continue
            used.add(name)
            mapping.append((index, name))
        candidates.append({
            "path": path,
            "format": "BLK",
            "animation": animation,
            "base": base_name(path),
            "frame_end": _animation_frame_end(animation),
            "loop": loop_name(animation.loop_mode),
            "mapping": mapping,
            "compatible": (bool(bls_ok) and mesh is not None
                           and len(animation.tracks) - 1 == len(key_names)
                           and bool(mapping)),
        })

    for path in _animation_files(_bmd_animation_folders(bmd_path, "btp"),
                                 ".btp"):
        try:
            with open(path, "rb") as file:
                animation = btp_data.parse_btp(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        missing = any(entry.name not in available_materials
                      for entry in animation.entries)
        candidates.append({
            "path": path,
            "format": "BTP",
            "animation": animation,
            "base": base_name(path),
            "frame_end": int(btp_data.frame_end(animation)),
            "loop": loop_name(animation.loop_mode),
            "compatible": not missing,
        })

    for path in _animation_files(_bmd_animation_folders(bmd_path, "bpk"),
                                 ".bpk"):
        try:
            with open(path, "rb") as file:
                animation = bpk_data.parse_bpk(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        missing = any(entry.name not in available_materials
                      for entry in animation.entries)
        candidates.append({
            "path": path,
            "format": "BPK",
            "animation": animation,
            "base": base_name(path),
            "frame_end": int(animation.duration),
            "loop": loop_name(animation.loop_mode),
            "compatible": not missing,
        })

    for path in _animation_files(_bmd_animation_folders(bmd_path, "brk"),
                                 ".brk"):
        try:
            with open(path, "rb") as file:
                animation = brk_data.parse_brk(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        entries = list(animation.register) + list(animation.konst)
        missing = any(entry.name not in available_materials
                      for entry in entries)
        candidates.append({
            "path": path,
            "format": "BRK",
            "animation": animation,
            "base": base_name(path),
            "frame_end": int(brk_data.frame_end(animation)),
            "loop": loop_name(animation.loop_mode),
            "compatible": bool(entries) and not missing,
        })

    for path in _animation_files(_bmd_animation_folders(bmd_path, "btk"),
                                 ".btk"):
        try:
            with open(path, "rb") as file:
                animation = btk_data.parse_btk(file.read())
        except Exception as exc:
            failed(path, exc)
            continue
        missing = any(entry.name not in available_materials
                      for entry in animation.entries)
        candidates.append({
            "path": path,
            "format": "BTK",
            "animation": animation,
            "base": base_name(path),
            "frame_end": int(btk_data.frame_end(animation)),
            "loop": loop_name(animation.loop_mode),
            "compatible": bool(animation.entries) and not missing,
        })

    # Same name = same clip.  BCK decides whether a clip fits this model:
    # when it does not, the material files of that clip are not imported alone.
    # BLK is checked on its own because it belongs to a shape-key mesh, not to the
    # armature, and may match another mesh with the same clip name.  A material
    # file that does not fit only drops itself, so a usable BCK still imports.
    # Duration and loop mode decide which formats merge into one entry.
    groups = {}
    for item in candidates:
        groups.setdefault(item["base"].casefold(), []).append(item)

    for items in groups.values():
        broken = [item for item in items
                  if item["format"] == "BCK" and not item["compatible"]]
        for item in items:
            if not item["compatible"]:
                continue
            if broken and item["format"] in ("BTP", "BPK", "BRK", "BTK"):
                continue
            path = item["path"]
            try:
                if item["format"] == "BCK":
                    action = bck_import.import_bck(
                        context, path, scale=scale, set_scene_range=False,
                        report=report, target=arm, bck=item["animation"])
                    if action is None:
                        continue
                    entry = animation_registry.register_armature_action(
                        arm, action, item["base"], 0, item["frame_end"],
                        item["loop"], select=False, sort=False)
                    registry = animation_registry.registry_for(arm)
                elif item["format"] == "BLK":
                    action = blk_import.apply_blk_animation(
                        context, mesh, item["animation"], item["mapping"],
                        filepath=path, set_scene_range=False, report=report)
                    if action is None:
                        continue
                    entry = animation_registry.register_shape_action(
                        mesh, action, item["base"], 0, item["frame_end"],
                        item["loop"], select=False, sort=False)
                    registry = animation_registry.registry_for(mesh)
                elif item["format"] == "BTP":
                    entry = btp_import.import_btp(
                        context, owner, item["animation"], path,
                        report=report, name=item["base"])
                    registry = animation_registry.registry_for(owner)
                elif item["format"] == "BRK":
                    entry = brk_import.import_brk(
                        context, owner, item["animation"], path,
                        report=report, name=item["base"])
                    registry = animation_registry.registry_for(owner)
                elif item["format"] == "BTK":
                    entry = btk_import.import_btk(
                        context, owner, item["animation"], path,
                        report=report, name=item["base"])
                    registry = animation_registry.registry_for(owner)
                else:
                    entry = bpk_import.import_bpk(
                        context, owner, item["animation"], path,
                        report=report, name=item["base"])
                    registry = animation_registry.registry_for(owner)
            except Exception as exc:
                failed(path, exc)
                continue
            if entry is None:
                continue
            if registry is not None:
                registries[registry.as_pointer()] = registry
            imported += 1

    for registry in registries.values():
        animation_registry.sort_animations(registry)

    # Importing several actions leaves the last one assigned to the armature
    # and materials.  Make the list selection and the assigned actions agree.
    if registries:
        active_owner = animation_registry.owner_for(arm) or arm
        registry = animation_registry.registry_for(active_owner)
        entry = (animation_registry._active_entry(registry)
                 if registry is not None else None)
        if entry is not None:
            animation_registry.activate_animation(
                context, active_owner, entry)

    return imported


def _open_settings_dialog():
    try:
        bpy.ops.import_anim.j3d_settings("INVOKE_DEFAULT")
    except Exception as exc:  # pragma: no cover - only in unusual UI states
        print(f"J3D animation importer: could not open dialog: {exc}")

    return None


class BMD_ANIM_OT_import(Operator, ImportHelper):
    """Import J3D joint, shape-key, texture, color, TEV and texture-matrix
    animations (.bck/.blk/.btp/.bpk/.brk/.btk)"""
    bl_idname = "import_anim.j3d"
    bl_label = "Import Animations"
    bl_options = {"UNDO"}

    filename_ext = ".bck"
    filter_glob: StringProperty(default="*.bck;*.blk;*.btp;*.bpk;*.brk;*.btk",
                               options={"HIDDEN"})
    files: CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})
    filepath: StringProperty(subtype="FILE_PATH",
                             options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        if self.filepath and not self.files:
            return self.execute(context)

        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = []

        if self.files:
            directory = self.directory or os.path.dirname(self.filepath)

            for element in self.files:
                if element.name:
                    paths.append(os.path.join(directory, element.name))
        elif self.filepath:
            paths.append(self.filepath)

        if not paths:
            self.report({"ERROR"}, "No animation files selected")
            return {"CANCELLED"}

        return begin_import(context, paths, self)


class BMD_ANIM_OT_select_bls(Operator):
    bl_idname = "import_anim.j3d_select_bls"
    bl_label = "Select BLS File"
    bl_description = "Select the BLS file used to name and fill the BLK tracks"
    bl_options = {"INTERNAL"}

    filter_glob: StringProperty(default="*.bls", options={"HIDDEN"})
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, _event):
        settings = _get_settings(context)

        if settings is not None and settings.bls_filepath:
            self.filepath = settings.bls_filepath

        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _get_settings(context)

        if settings is not None:
            settings.bls_filepath = self.filepath

        return {"FINISHED"}


class BMD_ANIM_OT_settings(Operator):
    bl_idname = "import_anim.j3d_settings"
    bl_label = "Import J3D Animations"
    bl_description = ("Import the selected BCK, BLK, BTP, BPK, BRK and BTK "
                      "animations")
    bl_options = {"UNDO"}

    def invoke(self, context, _event):
        if not _ANIM_SESSION:
            self.report({"ERROR"}, "No animation files are loaded")
            return {"CANCELLED"}

        settings = _get_settings(context)

        if settings is None:
            self.report({"ERROR"}, "Animation import settings are unavailable")
            return {"CANCELLED"}

        _refresh(settings)

        return context.window_manager.invoke_props_dialog(
            self, width=720, confirm_text="Import")

    def draw(self, context):
        layout = self.layout
        settings = _get_settings(context)

        if settings is None:
            layout.label(text="Animation import settings are unavailable",
                         icon="ERROR")
            return

        row = layout.row()
        row.alert = settings.target is None
        row.prop(settings, "target")

        if settings.target is None:
            layout.label(
                text="Select the mesh or armature that should receive the "
                     "animations",
                icon="INFO")

        if _has_kind(settings, "BCK"):
            layout.prop(settings, "allow_fewer_bck")
            layout.prop(settings, "convert_units")

        if not settings.animations:
            layout.label(text="No animations to import", icon="ERROR")
            return

        rows = min(max(1, len(settings.animations)), MAX_ANIMATION_ROWS)
        layout.template_list(
            "BMD_ANIM_UL_import_animations", "",
            settings, "animations",
            settings, "active_animation",
            rows=rows,
            maxrows=MAX_ANIMATION_ROWS,
        )

        if _has_kind(settings, "BLK"):
            row = layout.row(align=True)
            row.prop(settings, "bls_filepath", text="BLS File")
            row.operator("import_anim.j3d_select_bls", text="",
                         icon="FILEBROWSER")

        if settings.warning:
            layout.label(text=settings.warning, icon="INFO")

        if settings.mismatch:
            layout.label(text=settings.mismatch, icon="INFO")

    def execute(self, context):
        settings = _get_settings(context)

        if not _ANIM_SESSION or settings is None or settings.target is None:
            self.report({"ERROR"}, "Animation import data is unavailable")
            return {"CANCELLED"}

        _refresh(settings)

        selected = [item for item in settings.animations
                    if item.include and item.compatible]

        if not selected:
            self.report({"WARNING"}, "No animations selected for import")
            return {"CANCELLED"}

        arm = bck_import._armature_for(settings.target)
        mesh = _mesh_for_target(context, settings.target)
        scale = 0.01 if settings.convert_units else 1.0
        imported = 0
        last_entry = None
        last_registry = None
        last_action = None
        registries = {}

        blk_selected = [item for item in selected if item.kind == "BLK"]
        key_names = []

        if blk_selected:
            if mesh is None:
                self.report({"ERROR"}, "The target has no mesh")
                return {"CANCELLED"}

            bls_path = settings.bls_filepath.strip()
            session = None

            if bls_path:
                session, _bls_error = blk_import._bls_session_for(mesh,
                                                                  bls_path)

            if session is not None:
                file_entry = session.files[0]
                keys = blk_import._animated_keys(file_entry)
                jobs = [
                    (key.new_name or key.name, key.record.slots, key.name)
                    for key in keys
                    if key.status == bls_session.UNIQUE
                ]
                base_keys = [key for key in file_entry.keys if key.is_base]
                base_name = base_keys[0].name if base_keys else None

                if jobs:
                    try:
                        bls_import.apply_shape_keys(
                            context, mesh, jobs,
                            delta_scale=blk_import._delta_scale(mesh),
                            base_key_name=base_name,
                        )
                    except Exception as exc:
                        self.report({"ERROR"}, f"BLS import failed: {exc}")
                        return {"CANCELLED"}

                key_names = [blk_import._key_target_name(key)
                             for key in keys]
            else:
                shape_keys = (mesh.data.shape_keys
                              if mesh.data is not None else None)
                key_names = ([block.name
                              for block in shape_keys.key_blocks[1:]]
                             if shape_keys else [])

        for item in selected:
            if item.kind != "BCK":
                continue

            if arm is None:
                self.report({"ERROR"},
                            f"{item.name}: the target has no armature")
                continue

            session_item = _session_for(item.filepath)
            parsed = (session_item[1]
                      if session_item is not None and session_item[0] == "BCK"
                      else None)

            try:
                action = bck_import.import_bck(
                    context, item.filepath, scale=scale,
                    set_scene_range=False, report=self.report,
                    target=arm, bck=parsed)
            except Exception as exc:
                self.report({"ERROR"}, f"{item.name}: {exc}")
                continue

            if action is not None:
                last_action = action
                base = os.path.splitext(os.path.basename(item.filepath))[0]
                frame_end = int(action.get("bmd_duration", 0))
                entry = animation_registry.register_armature_action(
                    arm, action, base, 0, frame_end,
                    animation_registry.loop_mode_name(action),
                    select=False, sort=False)

                if entry is not None:
                    registry = animation_registry.registry_for(arm)
                    last_entry = entry
                    last_registry = registry

                    if registry is not None:
                        registries[registry.as_pointer()] = registry

            imported += 1

        for item in selected:
            if item.kind != "BLK":
                continue

            if mesh is None:
                self.report({"ERROR"},
                            f"{item.name}: the target has no mesh")
                continue

            session_item = _session_for(item.filepath)

            if session_item is None:
                continue

            _kind, animation = session_item
            mapping = []
            used = set()

            for index in range(1, len(animation.tracks)):
                key_index = index - 1

                if key_index >= len(key_names):
                    break

                name = key_names[key_index]

                if not name or name in used:
                    continue

                used.add(name)
                mapping.append((index, name))

            if not mapping:
                self.report(
                    {"WARNING"},
                    f"{item.name}: no tracks could be assigned to shape keys")
                continue

            try:
                action = blk_import.apply_blk_animation(
                    context, mesh, animation, mapping,
                    filepath=item.filepath,
                    set_scene_range=False,
                    report=self.report,
                )
            except Exception as exc:
                self.report({"ERROR"}, f"{item.name}: {exc}")
                continue

            if action is not None:
                last_action = action
                base = os.path.splitext(os.path.basename(item.filepath))[0]
                frame_end = int(action.get("bmd_duration",
                                           animation.duration))
                entry = animation_registry.register_shape_action(
                    mesh, action, base, 0, frame_end,
                    animation_registry.loop_mode_name(action),
                    select=False, sort=False)

                if entry is not None:
                    registry = animation_registry.registry_for(mesh)
                    last_entry = entry
                    last_registry = registry

                    if registry is not None:
                        registries[registry.as_pointer()] = registry

            imported += 1

        owner = (animation_registry.owner_for(settings.target)
                 or settings.target)

        for item in selected:
            if item.kind not in {"BTP", "BPK", "BRK", "BTK"}:
                continue

            if owner is None or not bc.is_bmd_object(owner):
                self.report({"ERROR"},
                            f"{item.name}: the target has no BMD materials")
                continue

            session_item = _session_for(item.filepath)

            if session_item is None or session_item[0] != item.kind:
                continue

            if item.kind == "BTP":
                importer = btp_import.import_btp
            elif item.kind == "BPK":
                importer = bpk_import.import_bpk
            elif item.kind == "BTK":
                importer = btk_import.import_btk
            else:
                importer = brk_import.import_brk
            try:
                entry = importer(
                    context, owner, session_item[1], item.filepath,
                    report=self.report)
            except Exception as exc:
                self.report({"ERROR"}, f"{item.name}: {exc}")
                continue

            if entry is not None:
                registry = animation_registry.registry_for(owner)
                last_entry = entry
                last_registry = registry

                if registry is not None:
                    registries[registry.as_pointer()] = registry

                imported += 1

        for registry in registries.values():
            animation_registry.sort_animations(registry)

        if last_entry is not None and last_registry is not None:
            animation_registry._select_entry(last_registry, last_entry)
            owner = (animation_registry.owner_for(settings.target)
                     or settings.target)
            # Always apply the selected clip.  An earlier BCK/BTP/BLK file may
            # otherwise leave its action attached while another clip is
            # selected in the list.
            animation_registry.activate_animation(
                context, owner, last_entry)
        elif last_action is not None:
            context.scene.frame_start = 0
            context.scene.frame_end = int(last_action.get("bmd_duration", 0))

            try:
                context.scene.frame_set(0)
            except Exception:
                pass

        if (blk_selected and settings.bls_filepath.strip()
                and os.path.isfile(bpy.path.abspath(
                    settings.bls_filepath.strip()))):
            mesh["bmd_bls_source"] = bpy.path.abspath(
                settings.bls_filepath.strip())

        _ANIM_SESSION.clear()

        if not imported:
            self.report({"ERROR"}, "No animations were imported")
            return {"CANCELLED"}

        bc.remember_convert_units(
            context, settings.convert_units, settings.target)
        return {"FINISHED"}


def register_properties():
    bpy.types.Scene.bmd_anim_import_settings = PointerProperty(
        type=BMD_ANIM_ImportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_anim_import_settings"):
        del bpy.types.Scene.bmd_anim_import_settings


CLASSES = (
    BMD_ANIM_ImportItem,
    BMD_ANIM_ImportSettings,
    BMD_ANIM_UL_import_animations,
    BMD_ANIM_OT_import,
    BMD_ANIM_OT_select_bls,
    BMD_ANIM_OT_settings,
)
