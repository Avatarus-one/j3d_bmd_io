"""Unified export dialog for J3D animations (``.bck``, ``.blk``, ``.btp``,
``.bpk``, ``.brk`` and ``.btk``).

The dialog lists every mesh of the scene with the animations stored in its
:mod:`animation_registry` registry.  BCK, BLK, BTP, BPK, BRK and BTK can be
exported in one batch, optionally into ``bck`` / ``blk`` / ``btp`` / ``bpk`` /
``brk`` / ``btk`` sub-folders of an ``.arc`` hierarchy.
"""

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

from . import animation_registry as registry_data
from . import bck_export
from . import blk_export
from . import blender_common as bc
from . import bls_export_ui
from . import bpk_export
from . import brk_export
from . import btk_export
from . import btp_export
from .j3d import brk as brk_data
from .j3d import btk as btk_data


FORMAT_BCK = registry_data.FORMAT_BCK
FORMAT_BLK = registry_data.FORMAT_BLK
FORMAT_BTP = registry_data.FORMAT_BTP
FORMAT_BPK = registry_data.FORMAT_BPK
FORMAT_BRK = registry_data.FORMAT_BRK
FORMAT_BTK = registry_data.FORMAT_BTK
MAX_TREE_ROWS = 12
MAX_KEY_ROWS = 8
_SYNCING = False


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def _get_settings(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    return getattr(scene, "bmd_anim_export_settings", None)


def _mesh(name):
    obj = bpy.data.objects.get(name) if name else None

    if obj is None or obj.type != "MESH":
        return None

    return obj


def _entry(mesh_obj, name):
    return registry_data.find_animation(
        registry_data.registry_for(mesh_obj), name)


def _mesh_has_format(mesh_obj, entry, fmt):
    """True when *entry* stores *fmt* data for *mesh_obj*."""
    if mesh_obj is None or entry is None:
        return False

    if fmt == FORMAT_BCK:
        owner = registry_data.owner_for(mesh_obj)

        if owner is None or owner.type != "ARMATURE":
            return False

        return any(track.format == FORMAT_BCK and track.target == owner.name
                   and registry_data._track_has_keys(track)
                   for track in entry.tracks)

    if fmt in {FORMAT_BTP, FORMAT_BPK, FORMAT_BRK, FORMAT_BTK}:
        materials = {slot.material.name for slot in mesh_obj.material_slots
                     if slot.material is not None}
        return any(track.format == fmt and track.target in materials
                   and registry_data._track_has_keys(track)
                   for track in entry.tracks)

    return any(track.format == FORMAT_BLK and track.target == mesh_obj.name
               and registry_data._track_has_keys(track)
               for track in entry.tracks)


def _visible_formats(settings, mesh_obj, entry):
    formats = []

    if settings.export_bck and _mesh_has_format(mesh_obj, entry, FORMAT_BCK):
        formats.append(FORMAT_BCK)

    if settings.export_blk and _mesh_has_format(mesh_obj, entry, FORMAT_BLK):
        formats.append(FORMAT_BLK)

    if settings.export_btp and _mesh_has_format(mesh_obj, entry, FORMAT_BTP):
        formats.append(FORMAT_BTP)

    if settings.export_bpk and _mesh_has_format(mesh_obj, entry, FORMAT_BPK):
        formats.append(FORMAT_BPK)

    if settings.export_brk and _mesh_has_format(mesh_obj, entry, FORMAT_BRK):
        formats.append(FORMAT_BRK)

    if settings.export_btk and _mesh_has_format(mesh_obj, entry, FORMAT_BTK):
        formats.append(FORMAT_BTK)

    return formats


def _selected_mesh(settings):
    return _mesh(settings.selected_mesh)


def _mesh_animations(settings, mesh_name):
    return [item for item in settings.animations
            if item.mesh_name == mesh_name]


def _mesh_can_export(settings, mesh_name):
    return any(item.enabled for item in _mesh_animations(settings, mesh_name))


def _mesh_selected(settings, mesh_name):
    return any(item.include for item in _mesh_animations(settings, mesh_name))


# ---------------------------------------------------------------------------
# Property updates
# ---------------------------------------------------------------------------

def _sync_mesh_checks(settings):
    for mesh_item in settings.meshes:
        mesh_item.include = _mesh_selected(settings, mesh_item.name)


def _refresh_formats(settings):
    """Recompute the type column and the checkbox state of every animation."""
    global _SYNCING

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        for item in settings.animations:
            mesh_obj = _mesh(item.mesh_name)
            entry = _entry(mesh_obj, item.name)

            if entry is not None:
                item.frame_start = int(entry.frame_start)
                item.frame_end = int(entry.frame_end)

            formats = _visible_formats(settings, mesh_obj, entry)
            item.types = ", ".join(formats)
            was_enabled = item.enabled
            item.enabled = bool(formats)

            if not item.enabled:
                item.include = False
            elif not was_enabled:
                item.include = True

        _sync_mesh_checks(settings)
    finally:
        _SYNCING = previous


def _formats_changed(self, context):
    if _SYNCING:
        return

    _refresh_formats(_get_settings(context))


def _mesh_include_changed(self, context):
    global _SYNCING

    if _SYNCING:
        return

    settings = _get_settings(context)

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        for item in settings.animations:
            if item.mesh_name == self.name and item.enabled:
                item.include = self.include
    finally:
        _SYNCING = previous


def _animation_include_changed(self, context):
    global _SYNCING

    if _SYNCING:
        return

    settings = _get_settings(context)

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        _sync_mesh_checks(settings)
    finally:
        _SYNCING = previous


def _store_keys(settings):
    mesh_obj = _mesh(settings.keys_mesh)

    if mesh_obj is not None:
        bls_export_ui._store_key_selection(settings, mesh_obj)


def _key_include_changed(self, context):
    if _SYNCING:
        return

    settings = _get_settings(context)

    if settings is not None:
        _store_keys(settings)


def _populate_keys(settings, mesh_obj):
    """Fill the shared shape-key list from *mesh_obj*."""
    global _SYNCING

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        _store_keys(settings)
        settings.keys.clear()
        settings.active_key = 0
        settings.keys_mesh = mesh_obj.name if mesh_obj is not None else ""
        stored = (bls_export_ui._stored_key_selection(mesh_obj)
                  if mesh_obj is not None else {})

        if mesh_obj is not None and mesh_obj.data is not None:
            shape_keys = mesh_obj.data.shape_keys

            if shape_keys is not None:
                for block in shape_keys.key_blocks[1:]:
                    item = settings.keys.add()
                    item.name = block.name
                    item.include = stored.get(block.name, True)
    finally:
        _SYNCING = previous


def _active_row_changed(self, context):
    global _SYNCING

    if _SYNCING:
        return

    index = self.active_tree_row

    if not (0 <= index < len(self.tree_rows)):
        return

    row = self.tree_rows[index]

    if not (0 <= row.mesh_index < len(self.meshes)):
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        self.selected_mesh = self.meshes[row.mesh_index].name
        _populate_keys(self, _mesh(self.selected_mesh))
    finally:
        _SYNCING = previous


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class BMD_ANIM_ExportMeshItem(PropertyGroup):
    name: StringProperty()
    include: BoolProperty(
        name="Export mesh", default=True,
        update=_mesh_include_changed, options=set())
    expanded: BoolProperty(name="Expanded", default=True, options=set())


class BMD_ANIM_ExportAnimItem(PropertyGroup):
    mesh_name: StringProperty()
    name: StringProperty()
    display_name: StringProperty()
    types: StringProperty()
    frame_start: IntProperty(default=0)
    frame_end: IntProperty(default=0)
    enabled: BoolProperty(default=True, options=set())
    include: BoolProperty(
        name="Export animation", default=True,
        update=_animation_include_changed, options=set())


class BMD_ANIM_ExportTreeRow(PropertyGroup):
    kind: StringProperty()
    mesh_index: IntProperty(default=0)
    anim_index: IntProperty(default=-1)


class BMD_ANIM_ExportKeyItem(PropertyGroup):
    name: StringProperty()
    include: BoolProperty(
        name="Export key", default=True,
        update=_key_include_changed, options=set())


def _bck_target(settings):
    """Mesh that owns the first BCK track in the export list."""
    if settings is None:
        return None

    for item in settings.animations:
        if FORMAT_BCK in item.types:
            return _mesh(item.mesh_name)

    return None


def _convert_units_changed(self, context):
    """Remember the user's Convert Units choice across dialogs."""
    if _SYNCING:
        return

    settings = _get_settings(context)
    bc.remember_convert_units(
        context, self.convert_units, _bck_target(settings))


class BMD_ANIM_ExportSettings(PropertyGroup):
    folder: StringProperty(
        name="Export Folder",
        description="Folder that receives the exported .bck, .blk, .btp, .bpk, "
                    ".brk and .btk files",
        subtype="DIR_PATH",
        default="",
        options=set(),
    )
    export_bck: BoolProperty(
        name="BCK",
        description="Export joint animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    export_blk: BoolProperty(
        name="BLK",
        description="Export shape key animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    export_btp: BoolProperty(
        name="BTP",
        description="Export texture pattern animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    export_bpk: BoolProperty(
        name="BPK",
        description="Export material color animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    export_brk: BoolProperty(
        name="BRK",
        description="Export TEV register and konst color animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    export_btk: BoolProperty(
        name="BTK",
        description="Export texture matrix animations",
        default=True,
        update=_formats_changed,
        options=set(),
    )
    arc_hierarchy: BoolProperty(
        name="Create .arc hierarchy",
        description="Write animations into bck/, blk/, btp/, bpk/, brk/ and "
                    "btk/ sub-folders",
        default=False,
        options=set(),
    )
    convert_units: BoolProperty(
        name="Convert Units",
        description="Convert Blender units to J3D units (scale 100)",
        default=True,
        update=_convert_units_changed,
        options=set(),
    )
    bck_available: BoolProperty(default=True, options=set())
    blk_available: BoolProperty(default=True, options=set())
    btp_available: BoolProperty(default=True, options=set())
    bpk_available: BoolProperty(default=True, options=set())
    brk_available: BoolProperty(default=True, options=set())
    btk_available: BoolProperty(default=True, options=set())
    meshes: CollectionProperty(type=BMD_ANIM_ExportMeshItem)
    animations: CollectionProperty(type=BMD_ANIM_ExportAnimItem)
    tree_rows: CollectionProperty(type=BMD_ANIM_ExportTreeRow)
    active_tree_row: IntProperty(
        default=0, min=0, update=_active_row_changed, options=set())
    keys: CollectionProperty(type=BMD_ANIM_ExportKeyItem)
    active_key: IntProperty(default=0, min=0, options=set())
    selected_mesh: StringProperty()
    keys_mesh: StringProperty()


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------

def _rebuild_tree(settings):
    settings.tree_rows.clear()

    for mesh_index, mesh_item in enumerate(settings.meshes):
        row = settings.tree_rows.add()
        row.kind = "mesh"
        row.mesh_index = mesh_index

        for anim_index, item in enumerate(settings.animations):
            if item.mesh_name != mesh_item.name:
                continue

            row = settings.tree_rows.add()
            row.kind = "animation"
            row.mesh_index = mesh_index
            row.anim_index = anim_index


def _scan_scene(context):
    """Register actions that were never added to a registry."""
    owners = set()

    for obj in context.scene.objects:
        if obj.type != "MESH":
            continue

        owner = registry_data.owner_for(obj)

        if owner is not None:
            owners.add(owner.as_pointer())

    for pointer in owners:
        owner = next((obj for obj in context.scene.objects
                      if obj.as_pointer() == pointer), None)

        if owner is None:
            continue

        try:
            registry_data.scan_actions(context, owner, select=False)
        except Exception:
            pass


def scene_has_animations(context):
    """True when any BMD mesh in the scene has registered animations."""
    scene = getattr(context, "scene", None)

    if scene is None:
        return False

    for obj in scene.objects:
        if obj.type != "MESH" or not bc.is_bmd_object(obj):
            continue

        owner = registry_data.owner_for(obj)

        if owner is None or "j3d_animations" not in owner:
            continue

        for entry in owner.j3d_animations.animations:
            if any(registry_data._track_has_keys(track)
                   for track in entry.tracks):
                return True

    return False


def _populate(settings, context):
    """Collect every mesh of the scene and its BCK/BLK/BTP/BPK/BRK/BTK animations."""
    global _SYNCING

    if settings is None:
        return

    previous = _SYNCING
    _SYNCING = True

    try:
        settings.meshes.clear()
        settings.animations.clear()
        settings.tree_rows.clear()
        settings.selected_mesh = ""
        settings.keys_mesh = ""
        settings.keys.clear()
        settings.active_key = 0
        has_bck = False
        has_blk = False
        has_btp = False
        has_bpk = False
        has_brk = False
        has_btk = False
        meshes = sorted(
            (obj for obj in context.scene.objects if obj.type == "MESH"),
            key=lambda obj: obj.name.casefold())

        for obj in meshes:
            if not bc.is_bmd_object(obj):
                continue

            reg = registry_data.registry_for(obj)

            if reg is None or not reg.animations:
                continue

            rows = []

            for entry in reg.animations:
                bck = _mesh_has_format(obj, entry, FORMAT_BCK)
                blk = _mesh_has_format(obj, entry, FORMAT_BLK)
                btp = _mesh_has_format(obj, entry, FORMAT_BTP)
                bpk = _mesh_has_format(obj, entry, FORMAT_BPK)
                brk = _mesh_has_format(obj, entry, FORMAT_BRK)
                btk = _mesh_has_format(obj, entry, FORMAT_BTK)

                if not (bck or blk or btp or bpk or brk or btk):
                    continue

                rows.append((entry, bck, blk, btp, bpk, brk, btk))

            if not rows:
                continue

            mesh_item = settings.meshes.add()
            mesh_item.name = obj.name
            mesh_item.include = True
            mesh_item.expanded = True

            for entry, bck, blk, btp, bpk, brk, btk in rows:
                has_bck = has_bck or bck
                has_blk = has_blk or blk
                has_btp = has_btp or btp
                has_bpk = has_bpk or bpk
                has_brk = has_brk or brk
                has_btk = has_btk or btk
                item = settings.animations.add()
                item.mesh_name = obj.name
                item.name = entry.name
                item.display_name = registry_data.entry_display_name(entry)
                item.frame_start = int(entry.frame_start)
                item.frame_end = int(entry.frame_end)
                item.include = True
                item.enabled = True

        settings.bck_available = has_bck
        settings.blk_available = has_blk
        settings.btp_available = has_btp
        settings.bpk_available = has_bpk
        settings.brk_available = has_brk
        settings.btk_available = has_btk
        settings.export_bck = has_bck
        settings.export_blk = has_blk
        settings.export_btp = has_btp
        settings.export_bpk = has_bpk
        settings.export_brk = has_brk
        settings.export_btk = has_btk
        _refresh_formats(settings)
        _rebuild_tree(settings)

        if settings.tree_rows:
            settings.active_tree_row = 0
            settings.selected_mesh = settings.meshes[0].name
            _populate_keys(settings, _mesh(settings.selected_mesh))

        first_bck_mesh = next(
            (_mesh(item.mesh_name) for item in settings.animations
             if FORMAT_BCK in item.types), None)
        settings.convert_units = bc.saved_convert_units(
            context, first_bck_mesh)
    finally:
        _SYNCING = previous


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _visible_tree_rows(settings):
    count = 0

    for mesh_item in settings.meshes:
        count += 1

        if mesh_item.expanded:
            count += len(_mesh_animations(settings, mesh_item.name))

    return count


def _is_expanded(settings, mesh_index):
    if 0 <= mesh_index < len(settings.meshes):
        return settings.meshes[mesh_index].expanded

    return True


class BMD_ANIM_UL_export_tree(UIList):
    """Mesh / animation tree with the exported format column."""

    bl_idname = "BMD_ANIM_UL_export_tree"

    def filter_items(self, context, data, propname):
        flags = []

        for row in getattr(data, propname):
            if row.kind == "mesh" or _is_expanded(data, row.mesh_index):
                flags.append(self.bitflag_filter_item)
            else:
                flags.append(0)

        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        settings = data

        if item.kind == "mesh":
            mesh_item = (settings.meshes[item.mesh_index]
                         if 0 <= item.mesh_index < len(settings.meshes)
                         else None)

            if mesh_item is None:
                return

            row = layout.row(align=True)
            row.alignment = "LEFT"
            check = row.row(align=True)
            check.enabled = _mesh_can_export(settings, mesh_item.name)
            check.prop(mesh_item, "include", text="")

            if _mesh_animations(settings, mesh_item.name):
                row.prop(
                    mesh_item, "expanded", text="",
                    icon=("TRIA_DOWN" if mesh_item.expanded else "TRIA_RIGHT"),
                    emboss=False)

            row.label(text=mesh_item.name, icon="MESH_DATA")
            return

        if not (0 <= item.anim_index < len(settings.animations)):
            return

        animation = settings.animations[item.anim_index]
        row = layout.row(align=True)
        row.label(text="", icon="BLANK1")
        check = row.row(align=True)
        check.enabled = animation.enabled
        check.prop(animation, "include", text="")
        name_col = row.row(align=True)
        name_col.enabled = animation.enabled
        name_col.label(text=animation.display_name or animation.name,
                       icon="ACTION")
        duration_col = row.column(align=True)
        duration_col.enabled = animation.enabled
        duration_col.ui_units_x = 3.2
        duration_col.alignment = "LEFT"
        duration_col.label(
            text=f"{animation.frame_start}..{animation.frame_end}")
        type_col = row.column(align=True)
        type_col.ui_units_x = 9.0
        type_col.alignment = "RIGHT"
        type_col.label(text=animation.types)


class BMD_ANIM_UL_export_keys(UIList):
    bl_idname = "BMD_ANIM_UL_export_keys"

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "include", text="")
        row.label(text=item.name, icon="SHAPEKEY_DATA")


def _selected_mesh_has_blk(settings):
    if not settings.export_blk:
        return False

    mesh_obj = _selected_mesh(settings)

    if (mesh_obj is None or mesh_obj.data is None
            or mesh_obj.data.shape_keys is None):
        return False

    reg = registry_data.registry_for(mesh_obj)

    if reg is None:
        return False

    return any(_mesh_has_format(mesh_obj, entry, FORMAT_BLK)
               for entry in reg.animations)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _safe_stem(name):
    stem = str(name or "").strip() or "animation"

    for char in '<>:"/\\|?*':
        stem = stem.replace(char, "_")

    return stem


def _selected_mesh_names(settings):
    return {item.name for item in settings.meshes if item.include}


def _conflicting_export_paths(settings):
    """File paths that would be written more than once with current checks."""
    if settings is None:
        return []
    selected = _selected_mesh_names(settings)
    seen = set()
    conflicts = []
    for item in settings.animations:
        if not (item.include and item.enabled
                and item.mesh_name in selected):
            continue
        mesh_obj = _mesh(item.mesh_name)
        if mesh_obj is None:
            continue
        entry = _entry(mesh_obj, item.name)
        if entry is None:
            continue
        name = registry_data.entry_display_name(entry)
        for fmt in _visible_formats(settings, mesh_obj, entry):
            path = _output_path(settings, name, fmt.lower())
            key = os.path.normcase(os.path.abspath(path))
            if key in seen:
                if path not in conflicts:
                    conflicts.append(path)
            else:
                seen.add(key)
    return conflicts


def _claim_export_path(path, claimed):
    """Keep the first file for a name and skip later duplicates."""
    key = os.path.normcase(os.path.abspath(path))
    if key in claimed:
        return False
    claimed.add(key)
    return True


def _output_path(settings, name, extension):
    folder = bpy.path.abspath(settings.folder).strip()

    if settings.arc_hierarchy:
        folder = os.path.join(folder, extension)

    return os.path.join(folder, f"{_safe_stem(name)}.{extension}")


def _export_bck_action(context, arm_obj, action, entry, path, scale,
                       operator):
    animation_data = arm_obj.animation_data
    previous_action = (animation_data.action
                       if animation_data is not None else None)
    previous_slot = (getattr(animation_data, "action_slot", None)
                     if animation_data is not None else None)

    try:
        registry_data._assign_action(arm_obj, action.name)
        bck_export.export_bck(
            context, path, scale, entry.loop_mode, operator.report,
            frame_start=entry.frame_start, frame_end=entry.frame_end,
            target=arm_obj)
    finally:
        animation_data = arm_obj.animation_data

        if animation_data is not None:
            animation_data.action = previous_action

            if (previous_slot is not None
                    and hasattr(animation_data, "action_slot")):
                try:
                    animation_data.action_slot = previous_slot
                except Exception:
                    pass


def _mesh_key_names(mesh_obj):
    """Shape keys selected for *mesh_obj* in its shared key list."""
    keys = mesh_obj.data.shape_keys if mesh_obj.data is not None else None

    if keys is None:
        return []

    names = [block.name for block in keys.key_blocks[1:]]

    if not names:
        return []

    stored = bls_export_ui._stored_key_selection(mesh_obj)

    if not stored:
        return names

    return [name for name in names if stored.get(name, True)]


def _export_all(context, settings, operator):
    folder = bpy.path.abspath(settings.folder).strip()

    if not folder:
        operator.report({"ERROR"}, "Select an export folder first")
        return {"CANCELLED"}

    if not (settings.export_bck or settings.export_blk
            or settings.export_btp or settings.export_bpk
            or settings.export_brk or settings.export_btk):
        operator.report(
            {"ERROR"},
            "Select BCK, BLK, BTP, BPK, BRK, BTK or any combination")
        return {"CANCELLED"}

    selected_meshes = {mesh_item.name for mesh_item in settings.meshes
                       if mesh_item.include}

    for mesh_name in selected_meshes:
        mesh_obj = _mesh(mesh_name)

        if mesh_obj is None or not bc.is_bmd_object(mesh_obj):
            operator.report({"ERROR"}, "Incorrect target")
            return {"CANCELLED"}

    jobs = [
        (item.mesh_name, item.name)
        for item in settings.animations
        if item.include and item.enabled and item.mesh_name in selected_meshes
    ]

    if not jobs:
        operator.report({"ERROR"}, "Select at least one animation to export")
        return {"CANCELLED"}

    try:
        os.makedirs(folder, exist_ok=True)

        if settings.arc_hierarchy:
            for fmt, enabled in ((FORMAT_BCK, settings.export_bck),
                                 (FORMAT_BLK, settings.export_blk),
                                 (FORMAT_BTP, settings.export_btp),
                                 (FORMAT_BPK, settings.export_bpk),
                                 (FORMAT_BRK, settings.export_brk),
                                 (FORMAT_BTK, settings.export_btk)):
                if enabled:
                    os.makedirs(
                        os.path.join(folder, fmt.lower()), exist_ok=True)
    except OSError as exc:
        operator.report({"ERROR"}, f"Could not create the export folder: {exc}")
        return {"CANCELLED"}

    scale = 100.0 if settings.convert_units else 1.0
    claimed_paths = set()
    skipped_paths = []
    done_bck = set()
    done_btp = set()
    done_bpk = set()
    done_brk = set()
    done_btk = set()
    written = 0
    errors = []

    for mesh_name, entry_name in jobs:
        mesh_obj = _mesh(mesh_name)
        entry = _entry(mesh_obj, entry_name)

        if mesh_obj is None or entry is None:
            continue

        if settings.export_bck:
            owner = registry_data.owner_for(mesh_obj)

            if owner is not None and owner.type == "ARMATURE":
                for track in entry.tracks:
                    if (track.format != FORMAT_BCK
                            or track.target != owner.name
                            or not registry_data._track_has_keys(track)):
                        continue

                    action = registry_data._track_action(track)

                    if action is None:
                        continue

                    dedupe = (FORMAT_BCK, owner.name, action.name)

                    if dedupe in done_bck:
                        break

                    done_bck.add(dedupe)
                    path = _output_path(
                        settings,
                        registry_data.entry_display_name(entry), "bck")
                    if not _claim_export_path(path, claimed_paths):
                        skipped_paths.append(path)
                        break

                    try:
                        _export_bck_action(
                            context, owner, action, entry, path, scale,
                            operator)
                        written += 1
                    except Exception as exc:
                        errors.append(f"{os.path.basename(path)}: {exc}")

                    break

        if settings.export_blk:
            for track in entry.tracks:
                if (track.format != FORMAT_BLK
                        or track.target != mesh_obj.name
                        or not registry_data._track_has_keys(track)):
                    continue

                action = registry_data._track_action(track)

                if action is None:
                    continue

                key_names = _mesh_key_names(mesh_obj)

                if not key_names:
                    errors.append(
                        f"{mesh_obj.name}: select at least one shape key")
                    break

                path = _output_path(
                    settings,
                    registry_data.entry_display_name(entry), "blk")
                if not _claim_export_path(path, claimed_paths):
                    skipped_paths.append(path)
                    break

                try:
                    blk_export.export_blk(
                        context, path, key_names, entry.loop_mode,
                        operator.report, target=mesh_obj, action=action,
                        frame_start=entry.frame_start,
                        frame_end=entry.frame_end)
                    written += 1
                except Exception as exc:
                    errors.append(f"{os.path.basename(path)}: {exc}")

                break

        if settings.export_btp:
            btp_tracks = [
                track for track in entry.tracks
                if track.format == FORMAT_BTP
                and registry_data._track_has_keys(track)
            ]

            if btp_tracks:
                dedupe = (entry.name,
                          tuple(sorted(track.target for track in btp_tracks)))

                if dedupe not in done_btp:
                    done_btp.add(dedupe)
                    pairs = []
                    loop_mode = entry.loop_mode
                    start = int(entry.frame_start)
                    end = max(start, int(entry.frame_end))
                    local_end = end - start
                    for track in btp_tracks:
                        action = registry_data._track_action(track)
                        if action is None:
                            continue
                        material = bpy.data.materials.get(track.target)
                        name = (bc.material_export_name(material)
                                if material is not None
                                else bc.strip_blender_suffix(track.target))
                        # One BTP entry per animated texture slot.
                        for tex_no in sorted(bc.btp_curve_slots(action)):
                            frames = btp_export.frames_from_action(
                                action, tex_no, start, end)
                            if frames:
                                pairs.append((name, tex_no, frames))

                    if pairs:
                        path = _output_path(
                            settings,
                            registry_data.entry_display_name(entry), "btp")
                        if not _claim_export_path(path, claimed_paths):
                            skipped_paths.append(path)
                            continue
                        # One duration/loop per clip entry, shared by every
                        # material format.
                        length = btp_export.header_length(
                            local_end, loop_mode)
                        unknown = sum(len(frames)
                                      for _target, _tex_no, frames in pairs)
                        try:
                            btp_export.export_btp(
                                path, pairs, loop_mode,
                                operator.report,
                                length=length, unknown=unknown)
                            written += 1
                        except Exception as exc:
                            errors.append(
                                f"{os.path.basename(path)}: {exc}")

        if settings.export_bpk:
            bpk_tracks = [
                track for track in entry.tracks
                if track.format == FORMAT_BPK
                and registry_data._track_has_keys(track)
            ]

            if bpk_tracks:
                dedupe = (entry.name,
                          tuple(sorted(track.target for track in bpk_tracks)))

                if dedupe not in done_bpk:
                    done_bpk.add(dedupe)
                    pairs = []
                    loop_mode = entry.loop_mode
                    start = int(entry.frame_start)
                    end = max(start, int(entry.frame_end))
                    duration = end - start
                    for track in bpk_tracks:
                        action = registry_data._track_action(track)
                        if action is None:
                            continue
                        material = bpy.data.materials.get(track.target)
                        from . import bpk_preview
                        base = (bpk_preview.base_color(material)
                                if material is not None
                                else (1.0, 1.0, 1.0, 1.0))
                        components = bpk_export.channels_from_action(
                            action, base, start, end)
                        if components is None:
                            continue
                        name = (bc.material_export_name(material)
                                if material is not None
                                else bc.strip_blender_suffix(track.target))
                        pairs.append((name, components))

                    if pairs:
                        path = _output_path(
                            settings,
                            registry_data.entry_display_name(entry), "bpk")
                        if not _claim_export_path(path, claimed_paths):
                            skipped_paths.append(path)
                            continue
                        try:
                            bpk_export.export_bpk(
                                path, pairs, loop_mode, duration,
                                operator.report)
                            written += 1
                        except Exception as exc:
                            errors.append(
                                f"{os.path.basename(path)}: {exc}")

        if settings.export_brk:
            brk_tracks = [
                track for track in entry.tracks
                if track.format == FORMAT_BRK
                and registry_data._track_has_keys(track)
            ]

            if brk_tracks:
                dedupe = (entry.name,
                          tuple(sorted(track.target for track in brk_tracks)))

                if dedupe not in done_brk:
                    done_brk.add(dedupe)
                    register_entries = []
                    konst_entries = []
                    loop_mode = entry.loop_mode
                    start = int(entry.frame_start)
                    end = max(start, int(entry.frame_end))
                    local_end = end - start
                    from . import brk_preview
                    for track in brk_tracks:
                        action = registry_data._track_action(track)
                        if action is None:
                            continue
                        material = bpy.data.materials.get(track.target)
                        base = (brk_preview.base_colors(material)
                                if material is not None else {})
                        name = (bc.material_export_name(material)
                                if material is not None
                                else bc.strip_blender_suffix(track.target))
                        reg, kon = brk_export.entries_from_action(
                            action, name, base, start, end, loop_mode)
                        register_entries.extend(reg)
                        konst_entries.extend(kon)

                    if register_entries or konst_entries:
                        path = _output_path(
                            settings,
                            registry_data.entry_display_name(entry), "brk")
                        if not _claim_export_path(path, claimed_paths):
                            skipped_paths.append(path)
                            continue
                        length = brk_data.header_length(local_end, loop_mode)
                        try:
                            brk_export.export_brk(
                                path, register_entries, konst_entries,
                                loop_mode, length, operator.report)
                            written += 1
                        except Exception as exc:
                            errors.append(
                                f"{os.path.basename(path)}: {exc}")

        if settings.export_btk:
            btk_tracks = [
                track for track in entry.tracks
                if track.format == FORMAT_BTK
                and registry_data._track_has_keys(track)
            ]

            if btk_tracks:
                dedupe = (entry.name,
                          tuple(sorted(track.target for track in btk_tracks)))

                if dedupe not in done_btk:
                    done_btk.add(dedupe)
                    entries = []
                    loop_mode = entry.loop_mode
                    start = int(entry.frame_start)
                    end = max(start, int(entry.frame_end))
                    local_end = end - start
                    for track in btk_tracks:
                        action = registry_data._track_action(track)
                        if action is None:
                            continue
                        material = bpy.data.materials.get(track.target)
                        if material is None:
                            continue
                        for matrix in btk_export.entries_from_action(
                                material, action, start, end, loop_mode):
                            entries.append((matrix.name, matrix))

                    if entries:
                        path = _output_path(
                            settings,
                            registry_data.entry_display_name(entry), "btk")
                        if not _claim_export_path(path, claimed_paths):
                            skipped_paths.append(path)
                            continue
                        length = btk_data.header_length(local_end, loop_mode)
                        try:
                            btk_export.export_btk(
                                path, entries, loop_mode, length,
                                operator.report)
                            written += 1
                        except Exception as exc:
                            errors.append(
                                f"{os.path.basename(path)}: {exc}")

    if skipped_paths:
        names = ", ".join(os.path.basename(path)
                          for path in skipped_paths[:4])
        operator.report(
            {"WARNING"},
            f"Skipped duplicate file name(s): {names}")

    if errors:
        operator.report({"ERROR"},
                        "Export failed: " + "; ".join(errors[:4]))
        return {"CANCELLED"}

    if not written:
        operator.report({"ERROR"}, "Nothing was exported")
        return {"CANCELLED"}

    settings.folder = folder
    bc.remember_convert_units(
        context, settings.convert_units, _bck_target(settings))
    operator.report(
        {"INFO"},
        f"Exported {written} animation file(s) to {folder}")
    return {"FINISHED"}


class BMD_ANIM_OT_export(Operator):
    bl_idname = "export_anim.j3d"
    bl_label = "Export J3D Animations"
    bl_description = ("Export the scene's BCK, BLK, BTP, BPK, BRK and BTK "
                      "animations")
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return scene_has_animations(context)

    def invoke(self, context, _event):
        settings = _get_settings(context)

        if settings is None:
            self.report({"ERROR"}, "Animation export settings are unavailable")
            return {"CANCELLED"}

        _scan_scene(context)

        if not settings.folder:
            blend_path = bpy.data.filepath

            if blend_path:
                settings.folder = os.path.dirname(blend_path)

        _populate(settings, context)
        return context.window_manager.invoke_props_dialog(
            self, width=760, confirm_text="Export")

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        settings = _get_settings(context)

        if settings is None:
            layout.label(text="Animation export settings are unavailable",
                         icon="ERROR")
            return

        invalid_target = False

        for mesh_item in settings.meshes:
            if not mesh_item.include:
                continue

            mesh_obj = _mesh(mesh_item.name)

            if mesh_obj is None or not bc.is_bmd_object(mesh_obj):
                invalid_target = True
                break

        if invalid_target:
            layout.label(text="Incorrect target", icon="ERROR")

        layout.prop(settings, "folder", text="Export Folder")

        row = layout.row(align=True)
        row.alignment = "LEFT"
        # Six compact format cells so the row does not stretch across the
        # whole dialog.
        formats = row.grid_flow(row_major=True, columns=6,
                                even_columns=True, even_rows=False,
                                align=True)
        for prop, label, available in (
                ("export_bck", "BCK", settings.bck_available),
                ("export_blk", "BLK", settings.blk_available),
                ("export_btp", "BTP", settings.btp_available),
                ("export_bpk", "BPK", settings.bpk_available),
                ("export_brk", "BRK", settings.brk_available),
                ("export_btk", "BTK", settings.btk_available)):
            cell = formats.row(align=True)
            cell.enabled = available
            cell.prop(settings, prop, text=label)

        layout.prop(settings, "arc_hierarchy")

        convert = layout.row()
        convert.enabled = settings.export_bck
        convert.prop(settings, "convert_units")

        layout.separator()
        layout.label(text="Animations", icon="ACTION")

        if not settings.tree_rows:
            return

        rows = min(max(1, _visible_tree_rows(settings)), MAX_TREE_ROWS)
        layout.template_list(
            "BMD_ANIM_UL_export_tree", "",
            settings, "tree_rows",
            settings, "active_tree_row",
            rows=rows,
            maxrows=MAX_TREE_ROWS,
        )

        if not any(item.include and item.enabled
                   for item in settings.animations):
            layout.label(text="Select at least one animation", icon="ERROR")

        conflicts = _conflicting_export_paths(settings)
        if conflicts:
            names = ", ".join(os.path.basename(path) for path in conflicts)
            layout.label(text=f"Conflicting file names: {names}",
                         icon="ERROR")

        if _selected_mesh_has_blk(settings):
            mesh_obj = _selected_mesh(settings)
            layout.separator()
            layout.label(text=f"Shape Keys ({mesh_obj.name})",
                         icon="SHAPEKEY_DATA")
            key_rows = min(max(1, len(settings.keys)), MAX_KEY_ROWS)
            layout.template_list(
                "BMD_ANIM_UL_export_keys", "",
                settings, "keys",
                settings, "active_key",
                rows=key_rows,
                maxrows=MAX_KEY_ROWS,
            )

            if not any(item.include for item in settings.keys):
                layout.label(text="Select at least one shape key",
                             icon="ERROR")

    def execute(self, context):
        settings = _get_settings(context)

        if settings is None:
            self.report({"ERROR"}, "Animation export settings are unavailable")
            return {"CANCELLED"}

        return _export_all(context, settings, self)


CLASSES = (
    BMD_ANIM_ExportMeshItem,
    BMD_ANIM_ExportAnimItem,
    BMD_ANIM_ExportTreeRow,
    BMD_ANIM_ExportKeyItem,
    BMD_ANIM_ExportSettings,
    BMD_ANIM_UL_export_tree,
    BMD_ANIM_UL_export_keys,
    BMD_ANIM_OT_export,
)


def register_properties():
    bpy.types.Scene.bmd_anim_export_settings = PointerProperty(
        type=BMD_ANIM_ExportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_anim_export_settings"):
        del bpy.types.Scene.bmd_anim_export_settings
