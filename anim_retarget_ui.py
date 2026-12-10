"""Retarget dialog for J3D armature animations."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Menu, Operator, PropertyGroup, UIList

from . import anim_retarget as ar
from . import anim_registry as reg


NONE_ID = "__none__"
MAX_ROWS = 10
MAX_TREE_ROWS = 12
_SYNCING = False
_ENUM_CACHE = {}


# ---------------------------------------------------------------------------
# Settings / shared helpers
# ---------------------------------------------------------------------------

def _get_settings(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    return getattr(scene, "bmd_anim_retarget_settings", None)


def _target_arm(settings):
    if settings is None:
        return None
    name = str(settings.target_armature or "")
    if not name or name == NONE_ID:
        return None
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "ARMATURE":
        return None
    return obj


def _source_arm(settings):
    if settings is None:
        return None
    obj = bpy.data.objects.get(str(settings.source_armature or ""))
    if obj is None or obj.type != "ARMATURE":
        return None
    return obj


def _clear_enum_cache():
    _ENUM_CACHE.clear()


def _cached(key, builder):
    items = _ENUM_CACHE.get(key)
    if items is None:
        items = builder()
        _ENUM_CACHE[key] = items
    return items


def _target_armature_items(self, context):
    settings = _get_settings(context)
    source = str(getattr(settings, "source_armature", "") or "")
    names = [obj.name for obj in ar.target_armatures(context)
             if obj.name != source]
    items = [(name, name, "Retarget into this armature") for name in names]
    if not items:
        items.append((NONE_ID, "None", "No other armature in the scene"))
    return items


def _target_bone_names(settings):
    target = _target_arm(settings)
    return ar._target_bone_names(target)


def _bone_target_items(self, context):
    settings = _get_settings(context)
    names = _target_bone_names(settings)

    def build():
        items = [(NONE_ID, "None", "Do not retarget this bone")]
        items.extend((name, name, "Target bone") for name in names)
        return items

    return _cached(("bones", "|".join(names)), build)


def _target_mesh_names(settings):
    target = _target_arm(settings)
    return [mesh.name for mesh in ar._target_meshes(target)]


def _mesh_target_items(self, context):
    settings = _get_settings(context)
    names = _target_mesh_names(settings)

    def build():
        items = [(NONE_ID, "None", "Do not retarget this mesh")]
        items.extend((name, name, "Target mesh") for name in names)
        return items

    return _cached(("meshes", "|".join(names)), build)


def _mesh_target_for(settings, source_mesh_name):
    for item in getattr(settings, "meshes", ()):
        if item.name == source_mesh_name:
            return _target_item_name(item.target)
    return ""


def _target_key_names(settings, source_mesh_name):
    mesh_name = _mesh_target_for(settings, source_mesh_name)
    mesh = bpy.data.objects.get(mesh_name) if mesh_name else None
    return ar._target_key_names(mesh)


def _key_target_items(self, context):
    settings = _get_settings(context)
    names = _target_key_names(settings, str(getattr(self, "mesh_name", "")))

    def build():
        items = [(NONE_ID, "None", "Do not retarget this shape key")]
        items.extend((name, name, "Target shape key") for name in names)
        return items

    return _cached(("keys", "|".join(names)), build)


def _target_material_names(settings):
    target = _target_arm(settings)
    return [material.name for material in ar._target_materials(target)]


def _material_target_items(self, context):
    settings = _get_settings(context)
    names = _target_material_names(settings)

    def build():
        items = [(NONE_ID, "None", "Do not retarget this material")]
        items.extend((name, name, "Target material") for name in names)
        return items

    return _cached(("materials", "|".join(names)), build)


def _material_target_for(settings, source_material_name):
    for item in getattr(settings, "materials", ()):
        if item.name == source_material_name:
            return _target_item_name(item.target)
    return ""


def _target_material_track_items(settings, source_material_name, fmt):
    material_name = _material_target_for(settings, source_material_name)
    target_owner = _target_arm(settings)
    owner_name = target_owner.name if target_owner is not None else ""

    def build():
        material = (bpy.data.materials.get(material_name)
                    if material_name else None)
        return ar.material_track_items(material, fmt, target_owner)

    return _cached(("material_tracks", owner_name, material_name, fmt), build)


def _track_target_items(self, context):
    settings = _get_settings(context)
    source_material = str(getattr(self, "material_name", ""))
    fmt = str(getattr(self, "format", ""))
    target_material = _material_target_for(settings, source_material)
    tracks = (_target_material_track_items(settings, source_material, fmt)
              if target_material else [])
    current = str(getattr(self, "target_key", "") or "")

    def build():
        if not target_material:
            return [(NONE_ID, "None", "Select a target material first")]
        items = [(NONE_ID, _auto_label(settings, self),
                  "Keep the source track index")]
        items.extend((key, label, "Target material track")
                     for key, label in tracks)
        if current and current not in {key for key, _label in tracks}:
            items.append((current, current, "Current target track"))
        return items

    return _cached(("tracks", target_material, source_material, fmt, current,
                    str(getattr(self, "internal", "")),
                    tuple((key, label) for key, label in tracks)), build)


def _target_item_name(value):
    return "" if not value or value == NONE_ID else str(value)


def _item_value(value):
    return NONE_ID if not value else str(value)


# ---------------------------------------------------------------------------
# Update callbacks
# ---------------------------------------------------------------------------

def _target_changed(self, context):
    if _SYNCING:
        return
    _clear_enum_cache()
    _refresh_all(self, context)


def _format_changed(self, context):
    if _SYNCING:
        return
    _clear_enum_cache()
    snapshot = _snapshot(self)
    _populate_source(self, context, preserve=snapshot)
    _populate_animations(self, snapshot.get("animations"))


def _rewrite_changed(self, context):
    if _SYNCING:
        return
    _populate_animations(self, _snapshot(self).get("animations"))


def _animation_include_changed(self, context):
    pass


def _mesh_target_changed(self, context):
    global _SYNCING
    if _SYNCING:
        return
    settings = _get_settings(context)
    if settings is None:
        return
    _clear_enum_cache()
    target = bpy.data.objects.get(_target_item_name(self.target))
    target_keys = ar._target_key_names(target)
    previous = _SYNCING
    _SYNCING = True
    try:
        for key in self.keys:
            if _target_item_name(key.target) not in target_keys:
                key.target = _item_value(ar._match_name(key.name,
                                                        target_keys))
    finally:
        _SYNCING = previous


def _track_target_material(settings, track):
    name = _material_target_for(settings, str(track.material_name))
    return bpy.data.materials.get(name) if name else None


def _track_missing(settings, track):
    """Auto is only a warning when the target lacks the matching track."""
    if _target_item_name(track.target) != "":
        return False
    target = _track_target_material(settings, track)
    if target is None:
        return False
    valid = ar.material_track_keys(target, track.format, _target_arm(settings))
    return track.internal not in valid


def _used_track_targets(settings, current):
    """Effective target keys already taken by neighbouring tracks.

    ``Auto`` resolves to the source internal key, so it participates in the
    duplicate check exactly like an explicitly chosen target track.
    """
    target_material = _material_target_for(settings, current.material_name)
    if not target_material:
        return set()
    current_key = (current.material_name, current.format, current.internal)
    used = set()
    for material in getattr(settings, "materials", ()):
        if _target_item_name(material.target) != target_material:
            continue
        for track in material.tracks:
            if track.format != current.format:
                continue
            key = (track.material_name, track.format, track.internal)
            if key == current_key:
                continue
            value = str(getattr(track, "target_key", "") or "")
            used.add(value if value else track.internal)
    return used


def _find_material_track(settings, material_name, fmt, internal):
    for material in getattr(settings, "materials", ()):
        if material.name != material_name:
            continue
        for track in material.tracks:
            if track.format == fmt and track.internal == internal:
                return track
    return None


def _auto_suffix(settings, track):
    fmt = str(track.format)
    internal = str(track.internal)
    if fmt == reg.FORMAT_BRK:
        return internal.upper()
    if fmt == reg.FORMAT_BTP:
        try:
            return f"Slot {int(internal[1:])}"
        except (TypeError, ValueError):
            return internal
    if fmt == reg.FORMAT_BTK:
        try:
            index = int(internal[1:])
        except (TypeError, ValueError):
            return internal
        try:
            from . import blender_mat as bm
            target = _track_target_material(settings, track)
            data = bm.material_data(target) if target is not None else None
            if data:
                return bm.texture_matrix_short_label(data, index)
        except Exception:
            pass
        return f"Tex Mtx {index}"
    if fmt == reg.FORMAT_BPK:
        return "Color"
    return internal


def _auto_label(settings, track):
    return f"Auto ({_auto_suffix(settings, track)})"


def _track_target_exists(settings, track):
    for key, _label in _target_material_track_items(
            settings, track.material_name, track.format):
        if key == track.internal:
            return True
    return False


def _track_target_label(settings, track):
    if not _material_target_for(settings, track.material_name):
        return "None"
    value = str(getattr(track, "target_key", "") or "")
    if not value:
        return _auto_label(settings, track)
    tracks = dict(_target_material_track_items(
        settings, track.material_name, track.format))
    return tracks.get(value, value)


def _track_target_icon(settings, track):
    if not _material_target_for(settings, track.material_name):
        return "NOT_FOUND"
    value = str(getattr(track, "target_key", "") or "")
    if not value and not _track_target_exists(settings, track):
        return "NOT_FOUND"
    return reg.FORMAT_ICONS.get(str(track.format), "NONE")


def _track_target_changed(self, context):
    if _SYNCING:
        return
    settings = _get_settings(context)
    self.target_key = _target_item_name(self.target)
    if settings is not None:
        self.missing = _track_missing(settings, self)


# ---------------------------------------------------------------------------
# Per-track target menu (same disabled-row pattern as the material panels)
# ---------------------------------------------------------------------------

_TRACK_MENUS = {}
_TRACK_MENU_COUNTER = 0


def _set_track_menu_operator(op, menu_key, target):
    material_name, fmt, internal = menu_key
    op.material_name = material_name
    op.format = fmt
    op.internal = internal
    op.target = target


def _draw_retarget_track_menu(self, context):
    layout = self.layout
    settings = _get_settings(context)
    material_name, fmt, internal = self.menu_key
    track = _find_material_track(settings, material_name, fmt, internal)
    if track is None:
        layout.label(text="Track is no longer available", icon="ERROR")
        return
    if not _material_target_for(settings, track.material_name):
        row = layout.column()
        row.enabled = False
        row.label(text="Select a target material first")
        return

    used = _used_track_targets(settings, track)

    row = layout.column()
    row.enabled = track.internal not in used
    exists = _track_target_exists(settings, track)
    auto_icon = (reg.FORMAT_ICONS.get(fmt) if exists else "NOT_FOUND")
    op = row.operator("bmd_shape_keys.retarget_track_set",
                      text=_auto_label(settings, track), icon=auto_icon)
    _set_track_menu_operator(op, self.menu_key, "")

    icon_name = reg.FORMAT_ICONS.get(fmt)
    for key, label in _target_material_track_items(
            settings, track.material_name, track.format):
        row = layout.column()
        row.enabled = key not in used
        if icon_name:
            op = row.operator("bmd_shape_keys.retarget_track_set",
                              text=label, icon=icon_name)
        else:
            op = row.operator("bmd_shape_keys.retarget_track_set",
                              text=label)
        _set_track_menu_operator(op, self.menu_key, key)


def _track_menu_id(material_name, fmt, internal):
    global _TRACK_MENU_COUNTER
    key = (str(material_name), str(fmt), str(internal))
    info = _TRACK_MENUS.get(key)
    if info is not None:
        return info["idname"]

    for _attempt in range(256):
        _TRACK_MENU_COUNTER += 1
        class_name = f"BMD_MT_retarget_track_{_TRACK_MENU_COUNTER}"
        cls = type(class_name, (Menu,), {
            "bl_label": "Target Track",
            "menu_key": key,
            "draw": _draw_retarget_track_menu,
        })
        cls.__module__ = __name__
        try:
            bpy.utils.register_class(cls)
        except Exception:
            continue
        _TRACK_MENUS[key] = {"idname": class_name, "class": cls}
        return class_name
    return ""


def _ensure_track_menu(track):
    track.menu_idname = _track_menu_id(
        track.material_name, track.format, track.internal)


def _unregister_track_menus():
    global _TRACK_MENU_COUNTER
    for info in list(_TRACK_MENUS.values()):
        try:
            bpy.utils.unregister_class(info["class"])
        except Exception:
            pass
    _TRACK_MENUS.clear()
    _TRACK_MENU_COUNTER = 0


# ---------------------------------------------------------------------------
# Bone / material / shape-key target menus
# ---------------------------------------------------------------------------

_VALUE_MENUS = {}
_VALUE_MENU_COUNTER = 0


def _find_bone_item(settings, name):
    for item in getattr(settings, "bones", ()):
        if item.name == name:
            return item
    return None


def _find_material_item(settings, name):
    for item in getattr(settings, "materials", ()):
        if item.name == name:
            return item
    return None


def _find_mesh_item(settings, name):
    for item in getattr(settings, "meshes", ()):
        if item.name == name:
            return item
    return None


def _find_key_item(settings, mesh_name, name):
    mesh = _find_mesh_item(settings, mesh_name)
    if mesh is None:
        return None
    for item in mesh.keys:
        if item.name == name:
            return item
    return None


def _used_bone_targets(settings, current):
    used = set()
    for item in getattr(settings, "bones", ()):
        if item.name == current.name:
            continue
        value = _target_item_name(item.target)
        if value:
            used.add(value)
    return used


def _used_material_targets(settings, current):
    used = set()
    for item in getattr(settings, "materials", ()):
        if item.name == current.name:
            continue
        value = _target_item_name(item.target)
        if value:
            used.add(value)
    return used


def _key_target_mesh_name(settings, mesh_name):
    mesh = _find_mesh_item(settings, mesh_name)
    return _target_item_name(mesh.target) if mesh is not None else ""


def _used_key_targets(settings, current):
    target_mesh = _key_target_mesh_name(settings, current.mesh_name)
    if not target_mesh:
        return set()
    used = set()
    for mesh in getattr(settings, "meshes", ()):
        if _target_item_name(mesh.target) != target_mesh:
            continue
        for item in mesh.keys:
            if (item.mesh_name == current.mesh_name
                    and item.name == current.name):
                continue
            value = _target_item_name(item.target)
            if value:
                used.add(value)
    return used


def _value_menu_targets(settings, kind, key):
    target = _target_arm(settings)
    if kind == "bone":
        return [(name, name, "BONE_DATA")
                for name in ar._target_bone_names(target)]
    if kind == "material":
        return [(material.name, material.name, "MATERIAL_DATA")
                for material in ar._target_materials(target)]
    if kind == "key":
        mesh_name = key[0] if key else ""
        target_mesh_name = _key_target_mesh_name(settings, mesh_name)
        mesh = bpy.data.objects.get(target_mesh_name) if target_mesh_name else None
        return [(name, name, "SHAPEKEY_DATA")
                for name in ar._target_key_names(mesh)]
    return []


def _value_menu_used(settings, kind, key):
    if kind == "bone":
        item = _find_bone_item(settings, key[0] if key else "")
        return _used_bone_targets(settings, item) if item is not None else set()
    if kind == "material":
        item = _find_material_item(settings, key[0] if key else "")
        return (_used_material_targets(settings, item)
                if item is not None else set())
    if kind == "key":
        mesh_name = key[0] if key else ""
        name = key[1] if len(key) > 1 else ""
        item = _find_key_item(settings, mesh_name, name)
        return _used_key_targets(settings, item) if item is not None else set()
    return set()


def _set_value_menu_operator(op, value_key, target):
    kind = value_key[0]
    op.kind = kind
    if kind == "key":
        op.mesh_name = value_key[1] if len(value_key) > 1 else ""
        op.owner_name = value_key[2] if len(value_key) > 2 else ""
    else:
        op.owner_name = value_key[1] if len(value_key) > 1 else ""
        op.mesh_name = ""
    op.target = target


def _draw_value_menu(self, context):
    layout = self.layout
    settings = _get_settings(context)
    key = self.value_key
    kind = key[0]
    if kind == "bone" and _find_bone_item(settings, key[1]) is None:
        layout.label(text="Bone is no longer available", icon="ERROR")
        return
    if kind == "material" and _find_material_item(settings, key[1]) is None:
        layout.label(text="Material is no longer available", icon="ERROR")
        return
    if kind == "key" and _find_key_item(settings, key[1], key[2]) is None:
        layout.label(text="Shape key is no longer available", icon="ERROR")
        return

    used = _value_menu_used(settings, kind, key[1:])
    row = layout.column()
    row.enabled = True
    op = row.operator("bmd_shape_keys.retarget_value_set", text="None")
    _set_value_menu_operator(op, key, "")

    if kind == "bone" and _target_arm(settings) is None:
        layout.label(text="Select a target armature first")
        return
    if kind == "material" and _target_arm(settings) is None:
        layout.label(text="Select a target armature first")
        return
    if kind == "key" and not _key_target_mesh_name(settings, key[1]):
        layout.label(text="Select a target mesh first")
        return

    for value, label, icon_name in _value_menu_targets(settings, kind,
                                                       key[1:]):
        row = layout.column()
        row.enabled = value not in used
        op = row.operator("bmd_shape_keys.retarget_value_set",
                          text=label, icon=icon_name)
        _set_value_menu_operator(op, key, value)


def _value_menu_id(kind, key):
    global _VALUE_MENU_COUNTER
    cache_key = (kind,) + tuple(key)
    info = _VALUE_MENUS.get(cache_key)
    if info is not None:
        return info["idname"]

    for _attempt in range(256):
        _VALUE_MENU_COUNTER += 1
        class_name = (f"BMD_MT_retarget_{kind}_"
                      f"{_VALUE_MENU_COUNTER}")
        cls = type(class_name, (Menu,), {
            "bl_label": "Target",
            "value_key": cache_key,
            "draw": _draw_value_menu,
        })
        cls.__module__ = __name__
        try:
            bpy.utils.register_class(cls)
        except Exception:
            continue
        _VALUE_MENUS[cache_key] = {"idname": class_name, "class": cls}
        return class_name
    return ""


def _ensure_value_menu(kind, item, *key):
    item.menu_idname = _value_menu_id(kind, key)


def _unregister_value_menus():
    global _VALUE_MENU_COUNTER
    for info in list(_VALUE_MENUS.values()):
        try:
            bpy.utils.unregister_class(info["class"])
        except Exception:
            pass
    _VALUE_MENUS.clear()
    _VALUE_MENU_COUNTER = 0


class BMD_OT_retarget_value_set(Operator):
    bl_idname = "bmd_shape_keys.retarget_value_set"
    bl_label = "Set Retarget Target"
    bl_options = {"REGISTER", "UNDO"}

    kind: StringProperty()
    owner_name: StringProperty()
    mesh_name: StringProperty()
    target: StringProperty()

    def execute(self, context):
        settings = _get_settings(context)
        item = None
        if self.kind == "bone":
            item = _find_bone_item(settings, self.owner_name)
        elif self.kind == "material":
            item = _find_material_item(settings, self.owner_name)
        elif self.kind == "key":
            item = _find_key_item(settings, self.mesh_name, self.owner_name)
        if item is None:
            return {"CANCELLED"}
        item.target = _item_value(self.target)
        return {"FINISHED"}


class BMD_OT_retarget_track_set(Operator):
    bl_idname = "bmd_shape_keys.retarget_track_set"
    bl_label = "Set Target Material Track"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty()
    format: StringProperty()
    internal: StringProperty()
    target: StringProperty()

    def execute(self, context):
        settings = _get_settings(context)
        track = _find_material_track(
            settings, self.material_name, self.format, self.internal)
        if track is None:
            return {"CANCELLED"}
        track.target = _item_value(self.target)
        track.target_key = _target_item_name(self.target)
        track.missing = _track_missing(settings, track)
        return {"FINISHED"}


def _material_target_changed(self, context):
    global _SYNCING
    if _SYNCING:
        return
    _clear_enum_cache()
    settings = _get_settings(context)
    target_owner = _target_arm(settings)
    target = bpy.data.materials.get(_target_item_name(self.target))
    previous = _SYNCING
    _SYNCING = True
    try:
        for track in self.tracks:
            track.target = NONE_ID
            track.target_key = ""
            valid = ar.material_track_keys(target, track.format, target_owner)
            track.missing = (target is not None
                             and track.internal not in valid)
    finally:
        _SYNCING = previous


# ---------------------------------------------------------------------------
# Property groups
# ---------------------------------------------------------------------------

class BMD_ANIM_RetargetBoneItem(PropertyGroup):
    name: StringProperty()
    menu_idname: StringProperty()
    target: EnumProperty(
        name="Target Bone", items=_bone_target_items,
        description="Bone that receives this source bone's animation")


class BMD_ANIM_RetargetKeyItem(PropertyGroup):
    mesh_name: StringProperty()
    name: StringProperty()
    menu_idname: StringProperty()
    target: EnumProperty(
        name="Target Key", items=_key_target_items,
        description="Shape key that receives this source key's animation")


class BMD_ANIM_RetargetMeshItem(PropertyGroup):
    name: StringProperty()
    target: EnumProperty(
        name="Target Mesh", items=_mesh_target_items,
        description="Mesh that receives this source mesh's shape animation",
        update=_mesh_target_changed)
    expanded: BoolProperty(default=True, options=set())
    keys: CollectionProperty(type=BMD_ANIM_RetargetKeyItem)


class BMD_ANIM_RetargetMeshRow(PropertyGroup):
    kind: StringProperty()
    mesh_index: IntProperty(default=0)
    key_index: IntProperty(default=0)


class BMD_ANIM_RetargetTrackItem(PropertyGroup):
    material_name: StringProperty()
    format: StringProperty()
    internal: StringProperty()
    label: StringProperty()
    target_key: StringProperty()
    menu_idname: StringProperty()
    missing: BoolProperty(default=False, options=set())
    target: EnumProperty(
        name="Target Track", items=_track_target_items,
        description="Target material track that receives this track",
        update=_track_target_changed)


class BMD_ANIM_RetargetMaterialItem(PropertyGroup):
    name: StringProperty()
    menu_idname: StringProperty()
    target: EnumProperty(
        name="Target Material", items=_material_target_items,
        description="Material that receives this source material's animation",
        update=_material_target_changed)
    expanded: BoolProperty(default=True, options=set())
    tracks: CollectionProperty(type=BMD_ANIM_RetargetTrackItem)


class BMD_ANIM_RetargetMaterialRow(PropertyGroup):
    kind: StringProperty()
    material_index: IntProperty(default=0)
    track_index: IntProperty(default=0)


class BMD_ANIM_RetargetAnimItem(PropertyGroup):
    name: StringProperty()
    display_name: StringProperty()
    formats: StringProperty()
    frame_start: IntProperty(default=0)
    frame_end: IntProperty(default=0)
    enabled: BoolProperty(default=True, options=set())
    include: BoolProperty(
        name="Retarget animation", default=True,
        update=_animation_include_changed, options=set())


class BMD_ANIM_RetargetSettings(PropertyGroup):
    source_armature: StringProperty(options=set())
    target_armature: EnumProperty(
        name="Target Armature", items=_target_armature_items,
        description="Armature that receives the animations",
        update=_target_changed)

    retarget_bck: BoolProperty(
        name="BCK", description="Retarget joint animations", default=True,
        update=_format_changed, options=set())
    retarget_blk: BoolProperty(
        name="BLK", description="Retarget shape key animations", default=True,
        update=_format_changed, options=set())
    retarget_btp: BoolProperty(
        name="BTP", description="Retarget texture pattern animations",
        default=True, update=_format_changed, options=set())
    retarget_bpk: BoolProperty(
        name="BPK", description="Retarget material color animations",
        default=True, update=_format_changed, options=set())
    retarget_brk: BoolProperty(
        name="BRK", description="Retarget TEV register and konst animations",
        default=True, update=_format_changed, options=set())
    retarget_btk: BoolProperty(
        name="BTK", description="Retarget texture matrix animations",
        default=True, update=_format_changed, options=set())

    bck_available: BoolProperty(default=True, options=set())
    blk_available: BoolProperty(default=True, options=set())
    btp_available: BoolProperty(default=True, options=set())
    bpk_available: BoolProperty(default=True, options=set())
    brk_available: BoolProperty(default=True, options=set())
    btk_available: BoolProperty(default=True, options=set())

    rewrite_existing: BoolProperty(
        name="Rewrite existing",
        description="Replace tracks that already exist in the target",
        default=False, update=_rewrite_changed, options=set())
    proportional_retarget: BoolProperty(
        name="Proportional Retargeting",
        description=("Scale bone translation by the rest-bone length ratio. "
                     "Bones whose data already matches are still copied "
                     "directly"),
        default=False, options=set())
    root_motion_compensation: BoolProperty(
        name="Compensate root motion",
        description=("Scale root translation by the target/source rest height "
                     "of the root bone relative to the armature origin"),
        default=False, options=set())

    show_bones: BoolProperty(default=True, options=set())
    show_meshes: BoolProperty(default=True, options=set())
    show_materials: BoolProperty(default=True, options=set())

    bones: CollectionProperty(type=BMD_ANIM_RetargetBoneItem)
    active_bone: IntProperty(default=0, min=0, options=set())
    meshes: CollectionProperty(type=BMD_ANIM_RetargetMeshItem)
    mesh_rows: CollectionProperty(type=BMD_ANIM_RetargetMeshRow)
    active_mesh_row: IntProperty(default=0, min=0, options=set())
    materials: CollectionProperty(type=BMD_ANIM_RetargetMaterialItem)
    material_rows: CollectionProperty(type=BMD_ANIM_RetargetMaterialRow)
    active_material_row: IntProperty(default=0, min=0, options=set())
    animations: CollectionProperty(type=BMD_ANIM_RetargetAnimItem)
    active_animation: IntProperty(default=0, min=0, options=set())


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------

def _snapshot(settings):
    bones = {item.name: _target_item_name(item.target)
             for item in settings.bones}
    meshes = {item.name: _target_item_name(item.target)
              for item in settings.meshes}
    shape_keys = {
        item.name: {key.name: _target_item_name(key.target)
                    for key in item.keys}
        for item in settings.meshes}
    materials = {item.name: _target_item_name(item.target)
                 for item in settings.materials}
    tracks = {}
    for item in settings.materials:
        for track in item.tracks:
            tracks[(item.name, track.format, track.internal)] = (
                _target_item_name(track.target))
    animations = {item.name: {"include": bool(item.include),
                              "enabled": bool(item.enabled)}
                  for item in settings.animations}
    return {
        "bones": bones,
        "meshes": meshes,
        "shape_keys": shape_keys,
        "materials": materials,
        "tracks": tracks,
        "animations": animations,
    }


def _populate_source(settings, context, preserve=None):
    global _SYNCING
    source = _source_arm(settings)
    target = _target_arm(settings)
    formats = ar.selected_formats(settings)
    data = ar.source_data(source, formats)
    profile = (ar.load_profile(target, source.name)
               if source is not None and target is not None else None)
    mapping = ar.build_mapping(source, target, profile=profile,
                               preserve=preserve, formats=formats)
    previous = _SYNCING
    _SYNCING = True
    try:
        while len(settings.bones):
            settings.bones.remove(0)
        for name in data["bones"]:
            item = settings.bones.add()
            item.name = name
            item.target = _item_value(mapping["bones"].get(name))
            _ensure_value_menu("bone", item, name)

        while len(settings.meshes):
            settings.meshes.remove(0)
        for source_mesh, keys in data["meshes"].items():
            mesh_item = settings.meshes.add()
            mesh_item.name = source_mesh
            mesh_item.target = _item_value(
                mapping["meshes"].get(source_mesh))
            mesh_item.expanded = True
            key_mapping = mapping["shape_keys"].get(source_mesh, {})
            for key in keys:
                key_item = mesh_item.keys.add()
                key_item.mesh_name = source_mesh
                key_item.name = key
                key_item.target = _item_value(key_mapping.get(key))
                _ensure_value_menu("key", key_item, source_mesh, key)

        while len(settings.materials):
            settings.materials.remove(0)
        for material, items in data["materials"].items():
            material_item = settings.materials.add()
            material_item.name = material
            material_item.target = _item_value(
                mapping["materials"].get(material))
            material_item.expanded = True
            _ensure_value_menu("material", material_item, material)
            for fmt, internal in items:
                track = material_item.tracks.add()
                track.material_name = material
                track.format = fmt
                track.internal = internal
                track.label = ar.material_internal_label(fmt, internal)
                target_value = _item_value(
                    mapping["tracks"].get((material, fmt, internal)))
                track.target = target_value
                track.target_key = _target_item_name(target_value)
                track.missing = _track_missing(settings, track)
                _ensure_track_menu(track)

        # Existing profiles/older scenes may contain duplicate explicit
        # choices.  Keep the first one and turn later duplicates back to Auto
        # so the enum value always remains valid.
        seen = set()
        for material_item in settings.materials:
            target_material = _target_item_name(material_item.target)
            if not target_material:
                continue
            for track in material_item.tracks:
                value = str(track.target_key or "")
                effective = value if value else track.internal
                marker = (target_material, track.format, effective)
                if marker in seen and value:
                    track.target = NONE_ID
                    track.target_key = ""
                    track.missing = _track_missing(settings, track)
                else:
                    seen.add(marker)

        # Bones and source materials must not share one target.
        seen = set()
        for item in settings.bones:
            value = _target_item_name(item.target)
            if not value:
                continue
            if value in seen:
                item.target = NONE_ID
            else:
                seen.add(value)
        seen = set()
        for item in settings.materials:
            value = _target_item_name(item.target)
            if not value:
                continue
            if value in seen:
                item.target = NONE_ID
            else:
                seen.add(value)

        # Shape keys may only be duplicated across meshes that resolve to the
        # same target mesh.
        seen = {}
        for mesh in settings.meshes:
            target_mesh = _target_item_name(mesh.target)
            if not target_mesh:
                continue
            used = seen.setdefault(target_mesh, set())
            for key in mesh.keys:
                value = _target_item_name(key.target)
                if not value:
                    continue
                if value in used:
                    key.target = NONE_ID
                else:
                    used.add(value)
    finally:
        _SYNCING = previous
    settings.active_bone = 0
    _rebuild_mesh_rows(settings)
    _rebuild_material_rows(settings)


def _rebuild_mesh_rows(settings):
    global _SYNCING
    previous = _SYNCING
    _SYNCING = True
    try:
        while len(settings.mesh_rows):
            settings.mesh_rows.remove(0)
        for mesh_index, mesh_item in enumerate(settings.meshes):
            row = settings.mesh_rows.add()
            row.kind = "mesh"
            row.mesh_index = mesh_index
            for key_index, _key in enumerate(mesh_item.keys):
                row = settings.mesh_rows.add()
                row.kind = "key"
                row.mesh_index = mesh_index
                row.key_index = key_index
    finally:
        _SYNCING = previous
    settings.active_mesh_row = 0


def _rebuild_material_rows(settings):
    global _SYNCING
    previous = _SYNCING
    _SYNCING = True
    try:
        while len(settings.material_rows):
            settings.material_rows.remove(0)
        for material_index, material_item in enumerate(settings.materials):
            row = settings.material_rows.add()
            row.kind = "material"
            row.material_index = material_index
            for track_index, _track in enumerate(material_item.tracks):
                row = settings.material_rows.add()
                row.kind = "track"
                row.material_index = material_index
                row.track_index = track_index
    finally:
        _SYNCING = previous
    settings.active_material_row = 0


def _populate_animations(settings, include_map=None):
    global _SYNCING
    source = _source_arm(settings)
    target = _target_arm(settings)
    entries = ar.source_entries(source)
    include_map = include_map or {}
    previous = _SYNCING
    _SYNCING = True
    try:
        while len(settings.animations):
            settings.animations.remove(0)
        for entry in entries:
            target_entry = ar.target_entry_for(target, entry)
            formats = ar.transfer_formats(settings, entry, target_entry)
            item = settings.animations.add()
            item.name = entry.name
            item.display_name = reg.entry_display_name(entry)
            item.frame_start = int(entry.frame_start)
            item.frame_end = int(entry.frame_end)
            item.formats = ", ".join(formats)
            item.enabled = bool(formats)
            state = include_map.get(entry.name)
            if isinstance(state, dict):
                include = state.get("include", True)
                was_enabled = state.get("enabled", True)
            else:
                include = True if state is None else bool(state)
                was_enabled = True
            if item.enabled and not was_enabled:
                include = True
            item.include = bool(formats) and bool(include)
    finally:
        _SYNCING = previous
    settings.active_animation = 0


def _refresh_availability(settings, reset):
    global _SYNCING
    source = _source_arm(settings)
    entries = ar.source_entries(source) if source is not None else []
    previous = _SYNCING
    _SYNCING = True
    try:
        for fmt in ar.FORMAT_ORDER:
            available = any(ar.entry_format(entry, fmt) for entry in entries)
            setattr(settings, _availability_attr(fmt), available)
            if reset:
                setattr(settings, ar._format_attr(fmt), available)
    finally:
        _SYNCING = previous


def _availability_attr(fmt):
    return {
        reg.FORMAT_BCK: "bck_available",
        reg.FORMAT_BLK: "blk_available",
        reg.FORMAT_BTP: "btp_available",
        reg.FORMAT_BPK: "bpk_available",
        reg.FORMAT_BRK: "brk_available",
        reg.FORMAT_BTK: "btk_available",
    }[fmt]


def _refresh_all(settings, context):
    _populate_source(settings, context)
    _populate_animations(settings)


# ---------------------------------------------------------------------------
# UIList drawing
# ---------------------------------------------------------------------------

class BMD_ANIM_UL_retarget_bones(UIList):
    bl_idname = "BMD_ANIM_UL_retarget_bones"

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        row = layout.row(align=True)
        split = row.split(factor=0.5, align=True)
        left = split.row(align=True)
        left.label(text=item.name, icon="BONE_DATA")
        cell = split.row(align=True)
        cell.alignment = "EXPAND"
        value = _target_item_name(item.target)
        cell.alert = not value
        if item.menu_idname:
            cell.menu(item.menu_idname, text=value or "None",
                      icon="BONE_DATA" if value else "NOT_FOUND")
        else:
            cell.prop(item, "target", text="")


class BMD_ANIM_UL_retarget_meshes(UIList):
    bl_idname = "BMD_ANIM_UL_retarget_meshes"

    def filter_items(self, context, data, propname):
        settings = data
        flags = []
        for row in getattr(data, propname):
            if row.kind == "mesh":
                flags.append(self.bitflag_filter_item)
                continue
            mesh = (settings.meshes[row.mesh_index]
                    if 0 <= row.mesh_index < len(settings.meshes) else None)
            flags.append(self.bitflag_filter_item
                         if mesh is not None and mesh.expanded else 0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        settings = data
        row = layout.row(align=True)
        if item.kind == "mesh":
            mesh = (settings.meshes[item.mesh_index]
                    if 0 <= item.mesh_index < len(settings.meshes) else None)
            if mesh is None:
                return
            split = row.split(factor=0.5, align=True)
            left = split.row(align=True)
            left.prop(mesh, "expanded", text="",
                      icon=("TRIA_DOWN" if mesh.expanded else "TRIA_RIGHT"),
                      emboss=False)
            left.label(text=mesh.name, icon="MESH_DATA")
            cell = split.row(align=True)
            cell.alignment = "EXPAND"
            cell.alert = _target_item_name(mesh.target) == ""
            cell.prop(mesh, "target", text="")
            return
        material_mesh = (settings.meshes[item.mesh_index]
                         if 0 <= item.mesh_index < len(settings.meshes)
                         else None)
        if (material_mesh is None
                or not (0 <= item.key_index < len(material_mesh.keys))):
            return
        key = material_mesh.keys[item.key_index]
        split = row.split(factor=0.5, align=True)
        left = split.row(align=True)
        left.label(text="", icon="BLANK1")
        left.label(text=key.name, icon="SHAPEKEY_DATA")
        cell = split.row(align=True)
        cell.alignment = "EXPAND"
        value = _target_item_name(key.target)
        cell.alert = not value
        if key.menu_idname:
            cell.menu(key.menu_idname, text=value or "None",
                      icon="SHAPEKEY_DATA" if value else "NOT_FOUND")
        else:
            cell.prop(key, "target", text="")


class BMD_ANIM_UL_retarget_materials(UIList):
    bl_idname = "BMD_ANIM_UL_retarget_materials"

    def filter_items(self, context, data, propname):
        settings = data
        flags = []
        for row in getattr(data, propname):
            if row.kind == "material":
                flags.append(self.bitflag_filter_item)
                continue
            material = (settings.materials[row.material_index]
                        if 0 <= row.material_index < len(settings.materials)
                        else None)
            flags.append(self.bitflag_filter_item
                         if material is not None and material.expanded else 0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        settings = data
        row = layout.row(align=True)
        if item.kind == "material":
            material = (settings.materials[item.material_index]
                        if 0 <= item.material_index < len(settings.materials)
                        else None)
            if material is None:
                return
            split = row.split(factor=0.5, align=True)
            left = split.row(align=True)
            left.prop(material, "expanded", text="",
                      icon=("TRIA_DOWN" if material.expanded else "TRIA_RIGHT"),
                      emboss=False)
            left.label(text=material.name, icon="MATERIAL_DATA")
            cell = split.row(align=True)
            cell.alignment = "EXPAND"
            value = _target_item_name(material.target)
            cell.alert = not value
            if material.menu_idname:
                cell.menu(material.menu_idname, text=value or "None",
                          icon="MATERIAL_DATA" if value else "NOT_FOUND")
            else:
                cell.prop(material, "target", text="")
            return
        material = (settings.materials[item.material_index]
                    if 0 <= item.material_index < len(settings.materials)
                    else None)
        if (material is None
                or not (0 <= item.track_index < len(material.tracks))):
            return
        track = material.tracks[item.track_index]
        split = row.split(factor=0.5, align=True)
        left = split.row(align=True)
        left.label(text="", icon="BLANK1")
        left.label(text=f"{track.format}: {track.label}",
                   icon=reg.FORMAT_ICONS.get(track.format, "DOT"))
        cell = split.row(align=True)
        cell.alignment = "EXPAND"
        assigned = _target_item_name(material.target) != ""
        cell.enabled = assigned
        cell.alert = assigned and bool(track.missing)
        if track.menu_idname:
            cell.menu(track.menu_idname,
                      text=_track_target_label(settings, track),
                      icon=_track_target_icon(settings, track))
        else:
            cell.prop(track, "target", text="")


class BMD_ANIM_UL_retarget_animations(UIList):
    bl_idname = "BMD_ANIM_UL_retarget_animations"

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        row = layout.row(align=True)
        check = row.row(align=True)
        check.enabled = item.enabled
        check.prop(item, "include", text="")
        name_col = row.row(align=True)
        name_col.enabled = item.enabled
        name_col.label(text=item.display_name or item.name, icon="ACTION")
        duration = row.row(align=True)
        duration.alignment = "RIGHT"
        duration.ui_units_x = 2.5
        duration.enabled = item.enabled
        duration.label(text=f"{item.frame_start}..{item.frame_end}")
        formats = row.row(align=True)
        formats.alignment = "RIGHT"
        formats.ui_units_x = 7.5
        formats.enabled = item.enabled
        formats.label(text=item.formats)


# ---------------------------------------------------------------------------
# Target track menu
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------

def _expand_icon(expanded):
    return "TRIA_DOWN" if expanded else "TRIA_RIGHT"


def _section(layout, settings, prop, title, icon):
    box = layout.box()
    header = box.row(align=True)
    header.prop(settings, prop, text="", icon=_expand_icon(getattr(settings, prop)),
                emboss=False)
    header.label(text=title, icon=icon)
    return box if getattr(settings, prop) else None


class BMD_OT_animation_retarget(Operator):
    bl_idname = "bmd_shape_keys.animation_retarget"
    bl_label = "Retarget Animations"
    bl_description = "Retarget animation tracks from this armature to another"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        source = ar.source_armature(context)
        if source is None:
            return False
        return bool(ar.target_armatures(context, source))

    def invoke(self, context, _event):
        settings = _get_settings(context)
        if settings is None:
            self.report({"ERROR"}, "Retarget settings are unavailable")
            return {"CANCELLED"}

        source = ar.source_armature(context)
        if source is None:
            self.report({"ERROR"}, "Select an armature or its skinned mesh")
            return {"CANCELLED"}

        try:
            reg.scan_actions(context, reg.owner_for(source) or source,
                             select=False)
        except Exception:
            pass

        settings.source_armature = source.name
        candidates = [obj.name for obj in ar.target_armatures(context, source)]
        current = str(settings.target_armature or "")
        if current not in candidates:
            if not candidates:
                self.report({"ERROR"}, "There is no other armature to retarget to")
                return {"CANCELLED"}
            settings.target_armature = candidates[0]

        _clear_enum_cache()
        _refresh_availability(settings, reset=True)
        _refresh_all(settings, context)
        return context.window_manager.invoke_props_dialog(
            self, width=450, confirm_text="Retarget")

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        layout.use_property_split = False
        settings = _get_settings(context)

        if settings is None:
            layout.label(text="Retarget settings are unavailable", icon="ERROR")
            return

        source = _source_arm(settings)
        target = _target_arm(settings)

        if source is None:
            layout.label(text="The source armature is unavailable",
                         icon="ERROR")
            return

        target_row = layout.row()
        target_row.alert = target is None
        target_row.prop(settings, "target_armature", text="Target Armature")

        if not any(obj.name != source.name
                   for obj in ar.target_armatures(context, source)):
            layout.label(text="No other armature in the scene", icon="INFO")

        row = layout.row(align=True)
        row.alignment = "LEFT"
        formats = row.grid_flow(row_major=True, columns=6,
                                even_columns=True, even_rows=False,
                                align=True)
        for fmt in ar.FORMAT_ORDER:
            cell = formats.row(align=True)
            cell.enabled = bool(getattr(settings, _availability_attr(fmt)))
            cell.prop(settings, ar._format_attr(fmt), text=fmt)

        layout.prop(settings, "rewrite_existing")

        layout.separator()

        has_selected = any(item.include and item.enabled
                           for item in settings.animations)

        bone_box = _section(layout, settings, "show_bones",
                            "Bone Animations (BCK)", "ARMATURE_DATA")
        if bone_box is not None:
            if settings.bones:
                option = bone_box.row()
                option.enabled = bool(settings.retarget_bck
                                      and settings.bck_available)
                option.prop(settings, "proportional_retarget")
                root_option = bone_box.row()
                root_option.enabled = bool(settings.retarget_bck
                                           and settings.bck_available
                                           and settings.proportional_retarget)
                root_option.prop(settings, "root_motion_compensation")
            if not has_selected:
                bone_box.label(text="No animations selected for retargeting",
                               icon="INFO")
            elif settings.bones:
                rows = min(max(1, len(settings.bones)), MAX_ROWS)
                bone_box.template_list(
                    "BMD_ANIM_UL_retarget_bones", "",
                    settings, "bones", settings, "active_bone",
                    rows=rows, maxrows=MAX_TREE_ROWS)
            else:
                bone_box.label(text="No bone animations to retarget",
                               icon="INFO")

        mesh_box = _section(layout, settings, "show_meshes",
                            "Shape Key Animations (BLK)", "SHAPEKEY_DATA")
        if mesh_box is not None:
            if not has_selected:
                mesh_box.label(text="No animations selected for retargeting",
                               icon="INFO")
            elif settings.meshes:
                rows = min(max(1, len(settings.mesh_rows)), MAX_ROWS)
                mesh_box.template_list(
                    "BMD_ANIM_UL_retarget_meshes", "",
                    settings, "mesh_rows", settings, "active_mesh_row",
                    rows=rows, maxrows=MAX_TREE_ROWS)
            else:
                mesh_box.label(text="No shape key animations to retarget",
                               icon="INFO")

        material_box = _section(
            layout, settings, "show_materials",
            "Material Animations (BTP, BPK, BRK, BTK)", "MATERIAL")
        if material_box is not None:
            if not has_selected:
                material_box.label(text="No animations selected for retargeting",
                                   icon="INFO")
            elif settings.materials:
                rows = min(max(1, len(settings.material_rows)), MAX_ROWS)
                material_box.template_list(
                    "BMD_ANIM_UL_retarget_materials", "",
                    settings, "material_rows", settings, "active_material_row",
                    rows=rows, maxrows=MAX_TREE_ROWS)
            else:
                material_box.label(text="No material animations to retarget",
                                   icon="INFO")

        layout.separator()
        layout.label(text="Retargeted Animations", icon="ACTION")
        if settings.animations:
            rows = min(max(1, len(settings.animations)), MAX_ROWS)
            layout.template_list(
                "BMD_ANIM_UL_retarget_animations", "",
                settings, "animations", settings, "active_animation",
                rows=rows, maxrows=MAX_TREE_ROWS)
        else:
            layout.label(text="No animations to retarget", icon="INFO")

        if not any(item.include and item.enabled
                   for item in settings.animations):
            layout.label(text="Select at least one animation", icon="ERROR")

    def execute(self, context):
        settings = _get_settings(context)
        if settings is None:
            self.report({"ERROR"}, "Retarget settings are unavailable")
            return {"CANCELLED"}

        source = _source_arm(settings)
        target = _target_arm(settings)
        if source is None:
            self.report({"ERROR"}, "The source armature is unavailable")
            return {"CANCELLED"}
        if target is None:
            self.report({"ERROR"}, "Select a target armature")
            return {"CANCELLED"}

        mapping = ar.mapping_from_settings(settings)
        try:
            result = ar.execute(context, settings, mapping)
        except ar.RetargetError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        ar.save_profile(target, source.name, mapping)
        self.report(
            {"INFO"},
            f"Retargeted {result['animations']} animation(s) into "
            f"{target.name}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = (
    BMD_ANIM_RetargetBoneItem,
    BMD_ANIM_RetargetKeyItem,
    BMD_ANIM_RetargetMeshItem,
    BMD_ANIM_RetargetMeshRow,
    BMD_ANIM_RetargetTrackItem,
    BMD_ANIM_RetargetMaterialItem,
    BMD_ANIM_RetargetMaterialRow,
    BMD_ANIM_RetargetAnimItem,
    BMD_ANIM_RetargetSettings,
    BMD_ANIM_UL_retarget_bones,
    BMD_ANIM_UL_retarget_meshes,
    BMD_ANIM_UL_retarget_materials,
    BMD_ANIM_UL_retarget_animations,
    BMD_OT_retarget_track_set,
    BMD_OT_retarget_value_set,
    BMD_OT_animation_retarget,
)


def register_properties():
    bpy.types.Scene.bmd_anim_retarget_settings = PointerProperty(
        type=BMD_ANIM_RetargetSettings)


def unregister_properties():
    _unregister_track_menus()
    _unregister_value_menus()
    if hasattr(bpy.types.Scene, "bmd_anim_retarget_settings"):
        del bpy.types.Scene.bmd_anim_retarget_settings

